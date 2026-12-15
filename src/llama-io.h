#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "xxhash.h" // XXH3_64bits: the SIMD/parallel SOTA integrity hash (v7+)

struct ggml_tensor;
struct llama_file;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    virtual bool layout_only() const { return false; }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};

// FNV-1a 64 over a byte range; used by the differential slot save format (v5/v6)
static inline uint64_t seq_diff_fnv1a(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

// A streaming integrity-hash state that dispatches between the format hashes:
// FNV-1a (v5/v6) and XXH3 (v7+). The save and load share this so the version
// selects the algorithm while the I/O code stays format-agnostic. XXH3 is the
// SIMD/parallel SOTA hash (25+ GB/s); FNV-1a is kept only to verify old files.
struct seq_diff_hash_state {
    enum class algo_t : uint8_t { FNV1A, XXH3 };
    algo_t algo = algo_t::FNV1A;
    uint64_t fnv = 0xcbf29ce484222325ULL;  // FNV-1a accumulator
    XXH3_state_t * xxh = nullptr;          // XXH3 stream state (heap)

    void init(algo_t a) {
        algo = a;
        fnv = 0xcbf29ce484222325ULL;
        if (xxh != nullptr) {
            XXH3_freeState(xxh);
            xxh = nullptr;
        }
        if (a == algo_t::XXH3) {
            xxh = XXH3_createState();
            XXH3_64bits_reset(xxh);
        }
    }
    void update(const void * data, size_t n) {
        switch (algo) {
            case algo_t::FNV1A: fnv = seq_diff_fnv1a(fnv, data, n); break;
            case algo_t::XXH3:  XXH3_64bits_update(xxh, data, n);   break;
        }
    }
    uint64_t final() const {
        switch (algo) {
            case algo_t::FNV1A: return fnv;
            case algo_t::XXH3:  return XXH3_64bits_digest(xxh);
        }
        return 0;
    }
    seq_diff_hash_state() = default;
    ~seq_diff_hash_state() {
        if (xxh != nullptr) {
            XXH3_freeState(xxh);
            xxh = nullptr;
        }
    }
    seq_diff_hash_state(const seq_diff_hash_state &) = delete;
    seq_diff_hash_state & operator=(const seq_diff_hash_state &) = delete;
};

// ---------------------------------------------------------------------------
// prefetch ring buffer for the seq state restore (read) path
// ---------------------------------------------------------------------------
//
// The restore serializers (llama_io_read_v5view, llama_io_read_recr_v5)
// interleave small file reads (headers) with tensor reads (data), and every
// tensor read ends in a blocking host->device copy (ggml_backend_tensor_set).
// This class overlaps the file reads with that copy: a single worker thread
// owns the file handle and reads into caller-provided buffers ahead of the
// caller, which does the hash update and tensor_set itself.
//
// The ring is tracked with two monotonic u64 cursors, each written by exactly
// one thread:
//   tail - the caller: the next slot to claim; push() writes the item
//          (pos, size, dst) into slots[tail % N_SLOTS], advances tail and
//          returns the old value as the work handle
//   head - the worker: the number of claimed items it has read; it works
//          while head < tail, starting from head
// The slot index of a cursor is cursor % N_SLOTS; the ring holds the items
// [head, tail). The caller knows its item is ready when handle < head. The
// cursors only grow for the lifetime of the ring, so no wraparound handling
// is needed.
//
// invariants:
//   - the worker is the only thread that reads the file handle via the ring;
//     read_sync() is the sole main-thread file access and only runs once the
//     worker has no in-flight read
//   - items are read and consumed in push order, so the caller's hash updates
//     stay in canonical stream order (the worker never touches the hash)
//   - the caller's item buffers must stay alive until the pipe is finished;
//     the caller joins the pipe (finish()/join()) before freeing them
//   - the caller is both producer and consumer: it must not claim more than
//     N_SLOTS items before consuming (a claim that waited for space would
//     wait on itself)
//
// There are no locks or condvars: both threads spin-wait with short sleeps
// on the atomic cursors, and each cursor transition (release store by the
// writer, acquire load by the reader) publishes the slot descriptor / the
// buffer data to the other thread.
//
// LLAMA_SLOT_LOAD_PREFETCH=0 disables the pipeline (synchronous reads);
// the save-side callers pass their own env name (LLAMA_SLOT_SAVE_PREFETCH)
//
// When the caller pushed an item with raw=true (the v5view data chunks,
// after open_direct_read() on the file), the worker reads the
// sector-aligned range around the chunk through the unbuffered handle,
// bypassing the file cache: the item's destination must be an aligned
// buffer with slack for the edge sectors, and the data lands at
// dst + (pos - aligned_down(pos, A)); the consumer applies the skip
class llama_io_read_prefetch {
public:
    static constexpr size_t N_SLOTS = 4;

    explicit llama_io_read_prefetch(struct llama_file & file, const char * env = "LLAMA_SLOT_LOAD_PREFETCH");
    ~llama_io_read_prefetch();

    llama_io_read_prefetch(const llama_io_read_prefetch &) = delete;
    llama_io_read_prefetch & operator=(const llama_io_read_prefetch &) = delete;

    bool enabled() const;

    // claim a ring slot and queue a read of `size` bytes at `pos` into a
    // caller-owned buffer that must stay alive until the read is consumed;
    // raw=true marks the item for the unbuffered aligned-range read (see
    // the class comment); returns the work handle
    uint64_t push(uint64_t pos, size_t size, void * dst, bool raw = false);

    uint64_t next_handle() const { return tail; }

    // spin until the claimed read has landed in the caller buffer
    void wait_ready(uint64_t handle);

    // wait for the item, run apply() (e.g. hash update + tensor_set) and
    // time it; items are consumed in push order
    void consume(uint64_t handle, const std::function<void()> & apply);

    // synchronous read + apply for the small header fields: bypasses the
    // ring; when the pipeline is on, waits until the worker has no in-flight
    // read (the worker owns the file handle), then reads into a pipe-owned
    // buffer and runs apply() on the bytes
    void read_sync(uint64_t pos, size_t size, const std::function<void(const uint8_t *, size_t)> & apply);

    // stop the worker after it has drained the claimed items, join it and
    // rethrow the first error; idempotent
    void finish();

    // like finish(), but never rethrows (for destructors)
    void join();

    double t_read_ms()  const;  // worker file-read time
    double t_apply_ms() const;  // caller hash + tensor_set time

private:
    struct slot_t {
        uint64_t pos  = 0;
        size_t   size = 0;
        uint8_t * dst = nullptr;
        bool     raw  = false;
    };

    struct llama_file & f;

    bool on       = false;
    std::atomic_bool done = false; // caller -> worker: no more items will be claimed
    std::atomic_bool failed = false; // worker -> caller: a read failed, see eptr

    // cursors, one writer each, see the class comment
    std::atomic_uint64_t tail = 0;
    std::atomic_uint64_t head = 0;

    slot_t slots[N_SLOTS];
    std::exception_ptr eptr; // written by the worker, read once failed is set
    std::thread worker;
    std::vector<uint8_t> temp; // pipe-owned buffer for the disabled path

    size_t t_read_us  = 0; // worker only
    size_t t_apply_us = 0; // caller only

    void finish_impl(bool propagate);
    void worker_loop();
};

// ---------------------------------------------------------------------------
// prefetch ring buffer for the seq state save (write) path
// ---------------------------------------------------------------------------
//
// The save-side serializers (llama_io_write_diff, the slot checkpoint
// writer) interleave device->host tensor copies (ggml_backend_tensor_get)
// and per-chunk XXH3 hashing with the disk writes. This class moves the
// disk writes to a worker thread so the producer can overlap the two: it
// feeds finished chunks - already hashed and diff-decided - and the worker
// writes them to the file in push order.
//
// The ring is the mirror image of llama_io_read_prefetch, tracked with two
// monotonic u64 cursors, each written by exactly one thread:
//   tail - the caller: the next slot to claim; push() writes the item
//          (pos, size, src) into slots[tail % N_SLOTS], advances tail and
//          returns the old value as the work handle
//   head - the worker: the number of claimed items it has written; it
//          works while head < tail, starting from head
// The slot index of a cursor is cursor % N_SLOTS; the ring holds the items
// [head, tail). The caller knows its item is done when handle < head. The
// cursors only grow for the lifetime of the ring, so no wraparound
// handling is needed.
//
// invariants:
//   - the worker is the only thread that writes the file handle while the
//     pipeline is on; main-thread file access only happens after
//     finish()/join() (the worker is drained and joined)
//   - items are written in push order, so the caller's diff decisions stay
//     consistent with the on-disk layout (the worker never hashes)
//   - the caller's item buffers must stay alive until the item is consumed;
//     the caller waits (wait_ready) before reusing a buffer and joins the
//     pipe (finish()/join()) before freeing it
//   - the caller is both producer and consumer: it must not claim more than
//     N_SLOTS items before consuming (a claim that waited for space would
//     wait on itself)
//
// The worker's idle wait and wait_ready() both spin-wait with short
// sleeps on the atomic cursors (same protocol as the read prefetch); each
// cursor transition (release store by the writer, acquire load by the
// reader) publishes the slot descriptor to the other thread. A
// wait_ready stall is bounded by the worker's per-item write time, since
// the caller is at most N_SLOTS items ahead
//
// When the file was opened with open_raw_write(), each item is split
// into its sector-aligned middle (written through the unbuffered
// handle) and its unaligned head/tail (written buffered); the split is
// only taken when the item's source buffer is aligned to the position,
// which the caller arranges for the big chunks
//
// LLAMA_SLOT_SAVE_PREFETCH=0 disables the pipeline (synchronous writes)
class llama_io_write_prefetch {
public:
    static constexpr size_t N_SLOTS = 4;

    explicit llama_io_write_prefetch(struct llama_file & file, const char * env = "LLAMA_SLOT_SAVE_PREFETCH");
    ~llama_io_write_prefetch();

    llama_io_write_prefetch(const llama_io_write_prefetch &) = delete;
    llama_io_write_prefetch & operator=(const llama_io_write_prefetch &) = delete;

    // claim a ring slot and queue a write of `size` bytes from a
    // caller-owned buffer at `pos` in the file; the buffer must stay alive
    // until the write is consumed; returns the work handle
    uint64_t push(uint64_t pos, size_t size, const uint8_t * src);

    // block until the claimed write has reached the file
    void wait_ready(uint64_t handle);

    // stop the worker after it has drained the claimed items, join it and
    // rethrow the first error; idempotent
    void finish();

    // like finish(), but never rethrows (for destructors)
    void join();

    double t_write_ms() const;  // worker file-write time

private:
    struct slot_t {
        uint64_t pos  = 0;
        size_t   size = 0;
        const uint8_t * src = nullptr;
    };

    struct llama_file & f;

    bool on = false;
    std::atomic_bool done = false; // caller -> worker: no more items will be claimed
    std::atomic_bool failed = false; // worker -> caller: a write failed, see eptr

    // cursors, one writer each, see the class comment
    std::atomic_uint64_t tail = 0;
    std::atomic_uint64_t head = 0;

    slot_t slots[N_SLOTS];
    std::exception_ptr eptr; // written by the worker, read once failed is set
    std::thread worker;

    size_t t_write_us = 0; // worker only

    // per-sub-op write_item timing (worker or sync-path thread), logged once
    // by finish_impl after the worker has joined; per-item lines are enabled
    // with LLAMA_SLOT_SAVE_ITEM_TIMING=1
    size_t   t_head_us = 0;  // seek + buffered head write
    size_t   t_mid_us  = 0;  // seek + unbuffered middle write
    size_t   t_tail_us = 0;  // seek + buffered tail write
    size_t   t_full_us = 0;  // item written fully buffered (unaligned src)
    uint64_t n_split = 0;
    uint64_t n_full  = 0;
    double   max_item_ms = 0.0;
    uint64_t max_item_pos = 0;
    bool     item_timing_on = false;

    void finish_impl(bool propagate);
    void worker_loop();
    void log_item_timing();

    // write one item to the file, splitting off the sector-aligned middle
    // for the unbuffered handle when the source buffer is position-aligned
    void write_item(uint64_t pos, size_t size, const uint8_t * src);
};
