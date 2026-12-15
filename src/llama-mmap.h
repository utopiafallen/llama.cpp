#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    // extend or shrink the file to `size` bytes; the extended region is sparse
    // (no blocks are written); returns false on failure
    bool resize(size_t size);

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    // A second write-only handle opened with FILE_FLAG_NO_BUFFERING
    // (Windows only): sector-aligned writes bypass the file cache and go
    // straight to the device. Returns false when unsupported; the caller
    // keeps using the buffered handle then.
    bool open_raw_write();
    bool has_raw_write() const;
    size_t raw_alignment() const;
    void seek_raw(size_t offset) const;
    void write_raw_unbuffered(const void * ptr, size_t len) const;

    // The unbuffered read handle (FILE_FLAG_NO_BUFFERING on Windows,
    // O_DIRECT on Linux), opened on demand for the restore data phase so
    // the other readers of the same file keep the buffered handle.
    // open_direct_read() returns false when unsupported;
    // close_direct_read() gives the file back to the buffered handle.
    bool open_direct_read();
    void close_direct_read();
    // read the sector-aligned range covering [pos, pos+len) into an
    // aligned buffer of at least aligned_size(pos, len) bytes; the data
    // starts at buf + (pos - aligned_down(pos, A)); the buffered handle
    // is left untouched. Throws when the handle is not open
    void read_unbuffered_range(uint64_t pos, size_t len, uint8_t * buf) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;

    uint64_t mtime() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);
