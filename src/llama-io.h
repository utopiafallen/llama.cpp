#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "xxhash.h" // XXH3_64bits: the SIMD/parallel SOTA integrity hash (v7+)

struct ggml_tensor;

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
