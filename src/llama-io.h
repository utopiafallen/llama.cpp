#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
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
// interleave small file reads (headers) with tensor reads (data) and every
// tensor read ends in a blocking host->device copy (ggml_backend_tensor_set).
// This class overlaps the file reads with that copy: a single worker thread
// owns the file handle and fills a ring of slot buffers ahead of the
// consumer, which drains the items in stream order and does the hash update
// and tensor_set itself.
//
// invariants:
//   - the worker is the only thread that touches the file handle
//   - items are filled in the order they are pushed and the consumer drains
//     them in the same order, so the caller's hash updates stay in canonical
//     stream order (the worker never touches the hash)
//
// LLAMA_SLOT_LOAD_PREFETCH=0 disables the pipeline (synchronous reads);
// the save-side callers pass their own env name (LLAMA_SLOT_SAVE_PREFETCH)
class llama_io_read_prefetch {
public:
    static constexpr size_t N_SLOTS = 4;

    explicit llama_io_read_prefetch(struct llama_file & file, const char * env = "LLAMA_SLOT_LOAD_PREFETCH");
    ~llama_io_read_prefetch();

    llama_io_read_prefetch(const llama_io_read_prefetch &) = delete;
    llama_io_read_prefetch & operator=(const llama_io_read_prefetch &) = delete;

    bool enabled() const;

    // read `size` bytes at `pos` into the caller's `dst`; blocks until the
    // worker has read them (used for the small header fields)
    void read(void * dst, uint64_t pos, size_t size);

    // enqueue a read of `size` bytes at `pos` into a ring slot; returns the
    // slot index. The worker fills it; the consumer drains with consume()
    int push(uint64_t pos, size_t size);

    // wait until the pushed slot is filled, run apply(buf, size) on the data
    // (e.g. hash update + tensor_set) and release the slot
    void consume(int slot, const std::function<void(const uint8_t *, size_t)> & apply);

    // synchronous read + apply (used when the pipeline is disabled): reads
    // the bytes and runs apply() on them, no deferral
    void read_sync(uint64_t pos, size_t size, const std::function<void(const uint8_t *, size_t)> & apply);

    // drain any in-flight reads, join the worker, rethrow the first error;
    // idempotent
    void finish();

    double t_read_ms()  const;  // worker file-read time
    double t_apply_ms() const;  // consumer hash + tensor_set time

private:
    struct slot_t {
        uint64_t pos  = 0;
        size_t   size = 0;
        bool     ready = false;
        std::vector<uint8_t> buf;
    };

    struct llama_file & f;

    bool on       = false;
    bool finished = false;
    bool done     = false;  // no more items will be pushed

    std::vector<slot_t> slots;
    std::vector<int>    free_slots;
    std::deque<int>     fetch_q;   // slot indices the worker must fill
    std::vector<uint8_t> temp;     // synchronous (disabled) path

    std::mutex mtx;
    std::condition_variable cv_worker;  // worker: new item / done / error
    std::condition_variable cv_slot;    // consumer: slot filled / error
    std::condition_variable cv_free;    // worker: a slot was released
    std::exception_ptr eptr;

    std::thread worker;

    size_t t_read_us  = 0;
    size_t t_apply_us = 0;

    void finish_impl(bool propagate);
    void worker_loop();
    void wait_slot(int slot);
    void release(int slot);
};
