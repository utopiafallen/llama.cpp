#include "llama-io.h"

#include "llama-mmap.h"

#include <cstdlib>
#include <stdexcept>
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

llama_io_read_prefetch::llama_io_read_prefetch(struct llama_file & file) : f(file) {
    const char * e = getenv("LLAMA_SLOT_LOAD_PREFETCH");
    on = !(e && atoi(e) == 0);
    slots.resize(N_SLOTS);
    for (size_t i = 0; i < N_SLOTS; ++i) {
        free_slots.push_back((int) i);
    }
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

void llama_io_read_prefetch::read(void * dst, uint64_t pos, size_t size) {
    if (size == 0) {
        return;
    }
    if (!on) {
        f.seek((size_t) pos, SEEK_SET);
        f.read_raw(dst, size);
        return;
    }
    const int s = push(pos, size);
    wait_slot(s);
    memcpy(dst, slots[s].buf.data(), size);
    release(s);
}

int llama_io_read_prefetch::push(uint64_t pos, size_t size) {
    std::unique_lock<std::mutex> lk(mtx);
    cv_free.wait(lk, [this] { return !free_slots.empty() || eptr != nullptr || done; });
    if (eptr) {
        std::exception_ptr e = eptr;
        lk.unlock();
        std::rethrow_exception(e);
    }
    if (done) {
        throw std::runtime_error("llama_io_read_prefetch: push after finish");
    }
    const int s = free_slots.back();
    free_slots.pop_back();
    slots[s].pos   = pos;
    slots[s].size  = size;
    slots[s].ready = false;
    slots[s].buf.resize(size);
    fetch_q.push_back(s);
    lk.unlock();
    cv_worker.notify_one();
    return s;
}

void llama_io_read_prefetch::consume(int slot, const std::function<void(const uint8_t *, size_t)> & apply) {
    wait_slot(slot);
    const int64_t t0 = (int64_t) now_us();
    bool ok = true;
    try {
        apply(slots[slot].buf.data(), slots[slot].size);
    } catch (...) {
        ok = false;
    }
    t_apply_us += (size_t) ((int64_t) now_us() - t0);
    release(slot);
    if (!ok) {
        throw;
    }
}

void llama_io_read_prefetch::read_sync(uint64_t pos, size_t size, const std::function<void(const uint8_t *, size_t)> & apply) {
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
    {
        std::lock_guard<std::mutex> lk(mtx);
        done = true;
    }
    cv_worker.notify_all();
    cv_slot.notify_all();
    cv_free.notify_all();
    worker.join();
    if (propagate && eptr) {
        std::exception_ptr e = eptr;
        eptr = nullptr;
        std::rethrow_exception(e);
    }
}

void llama_io_read_prefetch::worker_loop() {
    for (;;) {
        int s = -1;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_worker.wait(lk, [this] { return !fetch_q.empty() || done || eptr != nullptr; });
            if (eptr != nullptr) {
                return;
            }
            if (!fetch_q.empty()) {
                s = fetch_q.front();
                fetch_q.pop_front();
            } else if (done) {
                return;
            } else {
                continue;   // spurious wakeup
            }
        }
        // the slot is owned by the worker until the consumer releases it
        const int64_t t0 = (int64_t) now_us();
        try {
            f.seek((size_t) slots[s].pos, SEEK_SET);
            f.read_raw(slots[s].buf.data(), slots[s].size);
            std::lock_guard<std::mutex> lk(mtx);
            t_read_us += (size_t) ((int64_t) now_us() - t0);
            slots[s].ready = true;
        } catch (...) {
            std::lock_guard<std::mutex> lk(mtx);
            t_read_us += (size_t) ((int64_t) now_us() - t0);
            eptr = std::current_exception();
        }
        cv_slot.notify_all();
    }
}

void llama_io_read_prefetch::wait_slot(int slot) {
    std::unique_lock<std::mutex> lk(mtx);
    cv_slot.wait(lk, [this, slot] { return slots[slot].ready || eptr != nullptr; });
    if (eptr) {
        std::exception_ptr e = eptr;
        lk.unlock();
        std::rethrow_exception(e);
    }
}

void llama_io_read_prefetch::release(int slot) {
    std::lock_guard<std::mutex> lk(mtx);
    slots[slot].ready = false;
    free_slots.push_back(slot);
    cv_free.notify_one();
}
