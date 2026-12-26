#pragma once

// Reusable worker pool that splits [0, total) into one contiguous range per thread.
// Copied with small changes from ../llm-inference-engine-cpp/src/kernels.cpp (same author, MIT).
// Workers sleep on a condition variable rather than spin, which suits a shared machine.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tern {

class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads) : num_threads_(std::max<size_t>(1, num_threads)) {
        for (size_t i = 0; i + 1 < num_threads_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t num_threads() const { return num_threads_; }

    void parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn) {
        if (total == 0) {
            return;
        }
        if (workers_.empty()) {
            fn(0, total);
            return;
        }
        const size_t chunk = (total + num_threads_ - 1) / num_threads_;
        const size_t main_begin = std::min(workers_.size() * chunk, total);
        {
            std::lock_guard<std::mutex> lock(mu_);
            current_fn_ = fn;
            current_total_ = total;
            next_worker_ = 0;
            remaining_done_ = workers_.size();
            ++generation_;
        }
        cv_start_.notify_all();
        if (main_begin < total) {
            fn(main_begin, total);
        }
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&]() { return remaining_done_ == 0; });
    }

private:
    void worker_loop() {
        size_t seen = 0;
        while (true) {
            std::function<void(size_t, size_t)> fn;
            size_t begin = 0;
            size_t end = 0;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_start_.wait(lock, [&]() { return stop_ || generation_ != seen; });
                if (stop_) {
                    return;
                }
                seen = generation_;
                const size_t tid = next_worker_++;
                const size_t chunk = (current_total_ + num_threads_ - 1) / num_threads_;
                begin = std::min(tid * chunk, current_total_);
                end = std::min(begin + chunk, current_total_);
                fn = current_fn_;
            }
            if (begin < end) {
                fn(begin, end);
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (--remaining_done_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    size_t num_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(size_t, size_t)> current_fn_;
    size_t current_total_ = 0;
    size_t generation_ = 0;
    size_t next_worker_ = 0;
    size_t remaining_done_ = 0;
    bool stop_ = false;
};

}  // namespace tern
