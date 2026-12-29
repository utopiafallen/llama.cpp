#include "llama-io.h"

#include "llama-impl.h"
#include "llama-mmap.h"

#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read(&str_size, sizeof(str_size));

    std::vector<char> buf(str_size);
    read(buf.data(), str_size);

    str.assign(buf.data(), str_size);
}

// ---------------------------------------------------------------------------
// llama_io_read_prefetch
// ---------------------------------------------------------------------------

static size_t now_us() {
    using namespace std::chrono;
    return (size_t) duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

llama_io_read_prefetch::llama_io_read_prefetch(struct llama_file & file, const char * env) : f(file) {
    const char * e = getenv(env);
    on = !(e && atoi(e) == 0);
    if (on) {
        worker = std::thread([this] { worker_loop(); });
    }
}

llama_io_read_prefetch::~llama_io_read_prefetch() {
    // a destructor may run while another error is already propagating -
    // never rethrow from here
    finish_impl(false);
}

bool llama_io_read_prefetch::enabled() const {
    return on;
}

uint64_t llama_io_read_prefetch::push(uint64_t pos, size_t size, void * dst, bool raw) {
    GGML_ASSERT(size > 0);
    GGML_ASSERT(dst != nullptr);
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (failed) {
        std::rethrow_exception(eptr);
    }
    if (done) {
        throw std::runtime_error("llama_io_read_prefetch: push after finish");
    }
    const uint64_t item = tail; // the caller is the sole writer of tail
    // wait for a free ring slot: the worker drains independently, so
    // spinning on head here cannot deadlock
    while (item - head.load(std::memory_order_acquire) >= N_SLOTS) {
        if (failed) {
            std::rethrow_exception(eptr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(0));
    }
    const size_t s = (size_t) (item % N_SLOTS);
    slots[s].pos  = pos;
    slots[s].size = size;
    slots[s].dst  = (uint8_t *) dst;
    slots[s].raw  = raw;
    tail.store(item + 1, std::memory_order_release); // the worker sees the slot once it sees tail
    return item;
}

void llama_io_read_prefetch::wait_ready(uint64_t handle) {
    for (;head <= handle;) { // head counts done items; item handle is done at head == handle+1
        if (failed) {
            std::rethrow_exception(eptr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(0));
    }
}

void llama_io_read_prefetch::consume(uint64_t handle, const std::function<void()> & apply) {
    wait_ready(handle);
    const int64_t t0 = (int64_t) now_us();
    bool ok = true;
    try {
        apply();
    } catch (...) {
        ok = false;
    }
    t_apply_us += (size_t) ((int64_t) now_us() - t0);
    if (!ok) {
        throw;
    }
}

void llama_io_read_prefetch::read_sync(uint64_t pos, size_t size, const std::function<void(const uint8_t *, size_t)> & apply) {
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (on) {
        // the file handle is worker-owned: wait until the worker has no
        // in-flight read, then read directly (an idle worker spins without
        // touching the handle, and the main thread is the only producer)
        for (; head != tail;) {
            if (failed) {
                std::rethrow_exception(eptr);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(0));
        }
    }
    temp.resize(size);
    const int64_t t0 = (int64_t) now_us();
    f.seek((size_t) pos, SEEK_SET);
    f.read_raw(temp.data(), size);
    t_read_us += (size_t) ((int64_t) now_us() - t0);
    const int64_t t1 = (int64_t) now_us();
    apply(temp.data(), size);
    t_apply_us += (size_t) ((int64_t) now_us() - t1);
}

void llama_io_read_prefetch::finish() {
    finish_impl(true);
}

void llama_io_read_prefetch::join() {
    finish_impl(false);
}

double llama_io_read_prefetch::t_read_ms()  const {
    return t_read_us / 1000.0;
}

double llama_io_read_prefetch::t_apply_ms() const {
    return t_apply_us / 1000.0;
}

void llama_io_read_prefetch::finish_impl(bool propagate) {
    if (!on || done) {
        return;
    }
    done = true;
    worker.join();
    if (propagate && failed) {
        std::rethrow_exception(eptr);
    }
}

void llama_io_read_prefetch::worker_loop() {
    for (;;) {
        if (head == tail) {
            if (done) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(0));
            continue;
        }

        const size_t s = (size_t) (head % N_SLOTS);
        const int64_t t0 = (int64_t) now_us();
        try {
            if (slots[s].raw && f.has_direct_io()) {
                // unbuffered: the dst buffer is aligned with slack for the
                // edge sectors, the data lands at
                // dst + (pos - aligned_down(pos, A))
                f.read_unbuffered_range(slots[s].pos, slots[s].size, slots[s].dst);
            } else {
                f.seek((size_t) slots[s].pos, SEEK_SET);
                f.read_raw(slots[s].dst, slots[s].size);
            }
            t_read_us += (size_t) ((int64_t) now_us() - t0);
            head++; // the caller sees the buffer once it sees head
        } catch (...) {
            eptr = std::current_exception();
            failed = true;
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// llama_io_write_prefetch
// ---------------------------------------------------------------------------

llama_io_write_prefetch::llama_io_write_prefetch(struct llama_file & file, const char * env) : f(file) {
    const char * e = getenv(env);
    on = !(e && atoi(e) == 0);
    const char * e2 = getenv("LLAMA_SLOT_SAVE_ITEM_TIMING");
    item_timing_on = e2 != nullptr && atoi(e2) != 0;
    if (on) {
        worker = std::thread([this] { worker_loop(); });
    }
}

llama_io_write_prefetch::~llama_io_write_prefetch() {
    // a destructor may run while another error is already propagating -
    // never rethrow from here
    finish_impl(false);
}

uint64_t llama_io_write_prefetch::push(uint64_t pos, size_t size, const uint8_t * src) {
    GGML_ASSERT(size > 0);
    GGML_ASSERT(src != nullptr);
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (failed) {
        std::rethrow_exception(eptr);
    }
    if (done) {
        throw std::runtime_error("llama_io_write_prefetch: push after finish");
    }
    if (!on) {
        // synchronous path: write inline and advance both cursors so the
        // wait_ready() contract stays valid
        const int64_t t0 = (int64_t) now_us();
        write_item(pos, size, src);
        t_write_us += (size_t) ((int64_t) now_us() - t0);
        const uint64_t item = tail.load(std::memory_order_relaxed);
        head.store(item + 1, std::memory_order_relaxed);
        tail.store(item + 1, std::memory_order_relaxed);
        return item;
    }
    // wait for a free ring slot: the worker drains independently, so
    // spinning on head here cannot deadlock
    const uint64_t item = tail.load(std::memory_order_relaxed); // the caller is the sole writer of tail
    while (item - head.load(std::memory_order_acquire) >= N_SLOTS) {
        if (failed) {
            std::rethrow_exception(eptr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(0));
    }
    const size_t s = (size_t) (item % N_SLOTS);
    slots[s].pos  = pos;
    slots[s].size = size;
    slots[s].src  = src;
    tail.store(item + 1, std::memory_order_release); // the worker sees the slot once it sees tail
    return item;
}

void llama_io_write_prefetch::wait_ready(uint64_t handle) {
    // head counts done items; item handle is done at head == handle+1
    for (;head <= handle;) {
        if (failed) {
            std::rethrow_exception(eptr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(0));
    }
}

void llama_io_write_prefetch::finish() {
    finish_impl(true);
}

void llama_io_write_prefetch::join() {
    finish_impl(false);
}

double llama_io_write_prefetch::t_write_ms() const {
    return t_write_us / 1000.0;
}

void llama_io_write_prefetch::finish_impl(bool propagate) {
    if (done) {
        return;
    }
    done = true;
    if (on) {
        worker.join();
    }
    log_item_timing();
    if (propagate && failed) {
        std::rethrow_exception(eptr);
    }
}

void llama_io_write_prefetch::worker_loop() {
    for (;;) {
        if (head == tail) {
            if (done) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(0));
            continue;
        }

        const size_t s = (size_t) (head % N_SLOTS);
        const int64_t t0 = (int64_t) now_us();
        try {
            write_item(slots[s].pos, slots[s].size, slots[s].src);
            t_write_us += (size_t) ((int64_t) now_us() - t0);
            // the caller sees the job done once it sees head (the caller
            // spin-waits on it, like the read prefetch)
            head++;
        } catch (...) {
            eptr = std::current_exception();
            failed = true;
            return;
        }
    }
}

void llama_io_write_prefetch::write_item(uint64_t pos, size_t size, const uint8_t * src) {
    // NO_BUFFERING I/O needs a sector-aligned position, length and source
    // buffer; the unaligned head and tail of the data region go through the
    // buffered handle and the aligned middle through the unbuffered one.
    // The split is only taken when the source is aligned to the position
    // (src - pos) % A == 0, which the caller arranges for the big chunks;
    // everything else (plain slots, the unaligned tail of the file) is
    // written fully buffered
    const size_t A = f.raw_alignment();
    const int64_t t_item0 = (int64_t) now_us();
    if (A > 1 && ((uintptr_t) src % A) == (pos % A)) {
        const uint64_t h = (A - pos % A) % A; // unaligned head length
        const uint64_t raw_end = (pos + size) - (pos + size) % A;
        if (raw_end > pos + h) {
            const int64_t t0 = (int64_t) now_us();
            if (h > 0) {
                f.seek(pos, SEEK_SET);
                f.write_raw(src, h);
            }
            const int64_t t1 = (int64_t) now_us();
            f.seek_raw(pos + h);
            f.write_raw_unbuffered(src + h, (size_t) (raw_end - pos - h));
            const int64_t t2 = (int64_t) now_us();
            if (raw_end < pos + size) {
                f.seek(raw_end, SEEK_SET);
                f.write_raw(src + (size_t) (raw_end - pos), (size_t) (pos + size - raw_end));
            }
            const int64_t t3 = (int64_t) now_us();
            t_head_us += (size_t) (t1 - t0);
            t_mid_us  += (size_t) (t2 - t1);
            t_tail_us += (size_t) (t3 - t2);
            n_split++;
            const double item_ms = (double) (t3 - t_item0) / 1000.0;
            if (item_ms > max_item_ms) {
                max_item_ms = item_ms;
                max_item_pos = pos;
            }
            if (item_timing_on) {
                LLAMA_LOG_INFO("  write_item: pos=%llu size=%zu head=%8.3f mid=%8.3f tail=%8.3f ms\n",
                               (unsigned long long) pos, size,
                               (double) (t1 - t0) / 1000.0,
                               (double) (t2 - t1) / 1000.0,
                               (double) (t3 - t2) / 1000.0);
            }
            return;
        }
    }
    f.seek(pos, SEEK_SET);
    f.write_raw(src, size);
    const int64_t t_end = (int64_t) now_us();
    t_full_us += (size_t) (t_end - t_item0);
    n_full++;
    const double item_ms = (double) (t_end - t_item0) / 1000.0;
    if (item_ms > max_item_ms) {
        max_item_ms = item_ms;
        max_item_pos = pos;
    }
}

void llama_io_write_prefetch::log_item_timing() {
    const uint64_t n = n_split + n_full;
    if (n == 0) {
        return;
    }
    LLAMA_LOG_INFO("%s: n=%llu (split=%llu full=%llu) | head=%8.1f | mid=%8.1f | tail=%8.1f | full=%8.1f ms | max=%8.1f ms @ %llu\n",
                   __func__,
                   (unsigned long long) n, (unsigned long long) n_split, (unsigned long long) n_full,
                   t_head_us / 1000.0, t_mid_us / 1000.0, t_tail_us / 1000.0, t_full_us / 1000.0,
                   max_item_ms, (unsigned long long) max_item_pos);
}
