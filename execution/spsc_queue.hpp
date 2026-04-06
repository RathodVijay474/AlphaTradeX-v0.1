/**
 * execution/spsc_queue.hpp
 * =========================
 * Lock-Free Single-Producer / Single-Consumer Ring Queue — C++20.
 *
 * This header is intentionally standalone (no other project headers needed)
 * so it can be unit-tested in isolation.
 *
 * Design
 * ------
 *   - Capacity must be a power of two (checked at compile time via concept).
 *   - write_idx_ and read_idx_ are on separate cache lines to eliminate
 *     false sharing between producer and consumer threads.
 *   - Memory ordering follows the canonical Dmitry Vjukov SPSC idiom:
 *       producer: relaxed load of read_idx_, release store of write_idx_
 *       consumer: relaxed load of write_idx_, release store of read_idx_
 *   - std::span<const T> bulk_push / bulk_pop for batch processing.
 *
 * Compile
 * -------
 *   clang++ -std=c++20 -O3 -march=native -Wall
 *
 * Author: Senior Quant Systems Architect
 */

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

namespace neural_alpha {

inline constexpr std::size_t CACHE_LINE_BYTES = 64;

/**
 * @brief Bounded, lock-free SPSC ring queue.
 *
 * @tparam T        Element type — must be trivially copyable.
 * @tparam Capacity Ring size — must be a power of two (compile-time check).
 */
template <typename T, std::size_t Capacity>
    requires (std::has_single_bit(Capacity)) &&
             std::is_trivially_copyable_v<T>
class SPSCQueue {
public:
    static constexpr std::size_t MASK = Capacity - 1;

    SPSCQueue() noexcept
        : write_idx_{0}, read_idx_{0}
    {}

    SPSCQueue(const SPSCQueue&)            = delete;
    SPSCQueue& operator=(const SPSCQueue&) = delete;

    // ── Producer API ─────────────────────────────────────────────────────────

    /**
     * @brief Enqueue one item (producer thread only).
     * @return true on success; false if the queue is full.
     *
     * Complexity: O(1), ~10 ns when cache-hot.
     */
    [[nodiscard]] bool push(const T& item) noexcept {
        const std::size_t w    = write_idx_.load(std::memory_order_relaxed);
        const std::size_t next = (w + 1) & MASK;

        if (next == read_idx_.load(std::memory_order_acquire)) [[unlikely]]
            return false;   // full

        slots_[w] = item;
        write_idx_.store(next, std::memory_order_release);
        return true;
    }

    /**
     * @brief Enqueue a batch of items (producer thread only).
     *
     * @param items  std::span over items to enqueue.
     * @return Number of items actually enqueued (may be < items.size()).
     */
    std::size_t bulk_push(std::span<const T> items) noexcept {
        std::size_t n = 0;
        for (const auto& item : items) {
            if (!push(item)) break;
            ++n;
        }
        return n;
    }

    // ── Consumer API ─────────────────────────────────────────────────────────

    /**
     * @brief Dequeue one item (consumer thread only).
     * @return std::optional<T> — nullopt when queue is empty.
     *
     * Hot path: ~10 ns when cache-warm.
     */
    [[nodiscard]] std::optional<T> pop() noexcept {
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);

        if (r == write_idx_.load(std::memory_order_acquire)) [[unlikely]]
            return std::nullopt;    // empty

        T item = slots_[r];
        read_idx_.store((r + 1) & MASK, std::memory_order_release);
        return item;
    }

    /**
     * @brief Dequeue up to `max_items` items into `out` (consumer thread only).
     *
     * @param out       Destination span (must have room for at least max_items).
     * @param max_items Maximum number of items to dequeue.
     * @return Number of items dequeued.
     */
    std::size_t bulk_pop(std::span<T> out, std::size_t max_items) noexcept {
        std::size_t n = 0;
        while (n < max_items && n < out.size()) {
            auto item = pop();
            if (!item) break;
            out[n++] = *item;
        }
        return n;
    }

    // ── Observers (approximate — safe to call from either thread) ────────────

    /**
     * @brief True if the queue appears empty.
     *
     * @note Non-linearisable — for diagnostics only.
     */
    [[nodiscard]] bool empty() const noexcept {
        return read_idx_.load(std::memory_order_relaxed) ==
               write_idx_.load(std::memory_order_relaxed);
    }

    /**
     * @brief Approximate number of enqueued items.
     *
     * @note May be stale by the time it is used — for metrics only.
     */
    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t w = write_idx_.load(std::memory_order_relaxed);
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);
        return (w - r) & MASK;
    }

    [[nodiscard]] static constexpr std::size_t capacity() noexcept {
        return Capacity;
    }

    // ── Diagnostics ───────────────────────────────────────────────────────────

    [[nodiscard]] std::size_t write_index() const noexcept {
        return write_idx_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t read_index() const noexcept {
        return read_idx_.load(std::memory_order_relaxed);
    }

private:
    // Producer and consumer indices are on separate cache lines to avoid
    // false sharing — critical for sustaining throughput above ~50 MHz.
    alignas(CACHE_LINE_BYTES) std::atomic<std::size_t> write_idx_;
    alignas(CACHE_LINE_BYTES) std::atomic<std::size_t> read_idx_;

    // Slot storage — cache-line aligned to minimise latency on slot access.
    alignas(CACHE_LINE_BYTES) std::array<T, Capacity> slots_{};
};

}  // namespace neural_alpha
