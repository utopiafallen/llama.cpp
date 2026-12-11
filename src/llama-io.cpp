#include "llama-io.h"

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

// one pause between condition checks: a 0-duration sleep yields the
// remaining time slice to the other thread without blocking
static void io_spin_wait() {
    std::this_thread::sleep_for(std::chrono::milliseconds(0));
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

uint64_t llama_io_read_prefetch::push(uint64_t pos, size_t size, void * dst) {
    GGML_ASSERT(size > 0);
    GGML_ASSERT(dst != nullptr);
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (failed.load(std::memory_order_acquire)) {
        std::rethrow_exception(eptr);
    }
    if (done.load(std::memory_order_acquire)) {
        throw std::runtime_error("llama_io_read_prefetch: push after finish");
    }
    const uint64_t item = tail.load(std::memory_order_relaxed); // the caller is the sole writer of tail
    // the caller is both producer and consumer, so claiming while the ring is
    // full would wait on itself
    GGML_ASSERT(item - head.load(std::memory_order_acquire) < N_SLOTS);
    const size_t s = (size_t) (item % N_SLOTS);
    slots[s].pos  = pos;
    slots[s].size = size;
    slots[s].dst  = (uint8_t *) dst;
    tail.store(item + 1, std::memory_order_release); // the worker sees the slot once it sees tail
    return item;
}

void llama_io_read_prefetch::wait_ready(uint64_t handle) {
    for (;;) {
        if (failed.load(std::memory_order_acquire)) {
            std::rethrow_exception(eptr);
        }
        if (handle < head.load(std::memory_order_acquire)) {
            return;
        }
        io_spin_wait();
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

void llama_io_read_prefetch::read(void * dst, uint64_t pos, size_t size) {
    if (size == 0) {
        return;
    }
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (!on) {
        // the file handle is worker-owned when the pipeline is on - this is
        // the only main-thread file access path, so it must never run with a
        // live worker
        f.seek((size_t) pos, SEEK_SET);
        f.read_raw(dst, size);
        return;
    }
    const uint64_t handle = push(pos, size, dst);
    wait_ready(handle);
}

void llama_io_read_prefetch::read_sync(uint64_t pos, size_t size, const std::function<void(const uint8_t *, size_t)> & apply) {
    GGML_ASSERT(pos <= f.size() && size <= f.size() - pos);
    if (on) {
        // the file handle is worker-owned: wait until the worker has no
        // in-flight read, then read directly (an idle worker spins without
        // touching the handle, and the main thread is the only producer)
        for (;;) {
            if (failed.load(std::memory_order_acquire)) {
                std::rethrow_exception(eptr);
            }
            if (head.load(std::memory_order_acquire) == tail.load(std::memory_order_acquire)) {
                break;
            }
            io_spin_wait();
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
    if (!on || finished) {
        return;
    }
    finished = true;
    done.store(true, std::memory_order_release);
    worker.join();
    if (propagate && failed.load(std::memory_order_acquire)) {
        std::rethrow_exception(eptr);
    }
}

void llama_io_read_prefetch::worker_loop() {
    uint64_t h = 0; // local copy of head; the worker is the sole writer
    for (;;) {
        const uint64_t t = tail.load(std::memory_order_acquire);
        if (h < t) {
            const size_t s = (size_t) (h % N_SLOTS);
            const int64_t t0 = (int64_t) now_us();
            try {
                f.seek((size_t) slots[s].pos, SEEK_SET);
                f.read_raw(slots[s].dst, slots[s].size);
                t_read_us += (size_t) ((int64_t) now_us() - t0);
                head.store(h + 1, std::memory_order_release); // the caller sees the buffer once it sees head
                h++;
            } catch (...) {
                eptr = std::current_exception();
                failed.store(true, std::memory_order_release);
                return;
            }
            continue;
        }
        if (done.load(std::memory_order_acquire)) {
            return;
        }
        io_spin_wait();
    }
}
