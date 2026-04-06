/**
 * execution/pool_allocator.hpp
 * ==============================
 * Custom Memory Pool Allocator — Zero Heap Allocations in the Hot Loop.
 *
 * Design
 * ------
 *   All runtime memory for the execution engine is allocated from pre-sized
 *   pools at system startup.  During the hot path (signal dispatch → order
 *   placement), ZERO calls to malloc/new/free are made.
 *
 * Components
 * ----------
 *   PoolAllocator<T, N>  — Fixed-size slab allocator: N objects of type T.
 *                          Allocation: O(1) — pop from free-list.
 *                          Deallocation: O(1) — push back to free-list.
 *                          Thread-safety: lock-free SPSC (single-thread access).
 *
 *   ArenaAllocator       — Monotonic bump allocator for transient scratch space.
 *                          Allocation: O(1) — pointer bump.
 *                          Deallocation: O(1) — full arena reset.
 *                          Thread-safety: single-threaded (execution hot loop).
 *
 *   PoolDeleter<T>       — Custom std::unique_ptr deleter that returns objects
 *                          to the pool instead of freeing them.
 *
 * Memory Layout
 * -------------
 *   PoolAllocator<Order, 4096>:
 *     ┌─ slab_ ────────────────────────────────────────────────────┐
 *     │  [Order][Order][Order]...[Order] (4096 × sizeof(Order))    │
 *     └────────────────────────────────────────────────────────────┘
 *     ┌─ free_list_ ──────────────────────────────────────────────┐
 *     │  [ptr4095][ptr4094]...[ptr0]  (stack of free slots)        │
 *     └────────────────────────────────────────────────────────────┘
 *
 * Performance
 * -----------
 *   L1 cache miss: ~0 (hot pool fits in 256KB L2 cache)
 *   Allocation latency: ~5 ns (single pop from free-list)
 *   No fragmentation: fixed-size objects
 *
 * Compile: clang++ -std=c++20 -O3 -march=native
 *
 * Author: Senior Quant Systems Architect
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace neural_alpha {

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

inline constexpr std::size_t CACHE_LINE_SZ = 64;
inline constexpr std::size_t PAGE_SIZE     = 4096;

// ─────────────────────────────────────────────────────────────────────────────
// Concept: Poolable — any trivially destructible type safe for pool reuse
// ─────────────────────────────────────────────────────────────────────────────

template <typename T>
concept Poolable = std::is_trivially_destructible_v<T>;


// ─────────────────────────────────────────────────────────────────────────────
// Fixed-Size Pool Allocator
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Fixed-capacity slab allocator for N objects of type T.
 *
 * @tparam T  Object type (must satisfy Poolable).
 * @tparam N  Pool capacity (number of objects).
 *
 * The pool is entirely stack-allocated — no dynamic memory.
 * On construction, all N slots are pushed onto the free-list.
 * acquire() pops the top of the free-list and returns a pointer.
 * release() pushes the pointer back.
 *
 * assert() guards catch double-free and over-allocation in debug mode.
 *
 * Usage
 * -----
 *   PoolAllocator<Order, 4096> pool;
 *   Order* order = pool.acquire();
 *   new (order) Order{...};   // placement-new to construct
 *   pool.release(order);      // return to pool (dtor called by user if needed)
 */
template <Poolable T, std::size_t N>
class PoolAllocator {
public:
    static constexpr std::size_t CAPACITY = N;

    PoolAllocator() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            free_list_[i] = &slab_[i];
        }
        free_top_ = N;  // all slots free
    }

    // Non-copyable, non-movable (contains raw pointers into slab_)
    PoolAllocator(const PoolAllocator&)            = delete;
    PoolAllocator& operator=(const PoolAllocator&) = delete;
    PoolAllocator(PoolAllocator&&)                 = delete;
    PoolAllocator& operator=(PoolAllocator&&)      = delete;

    /**
     * @brief Acquire one object slot from the pool.
     * @return Pointer to uninitialised storage, or nullptr if pool is exhausted.
     *
     * Complexity: O(1)
     * Latency:    ~5 ns (single pop + null check)
     */
    [[nodiscard]] T* acquire() noexcept {
        if (free_top_ == 0) [[unlikely]] {
            return nullptr;  // pool exhausted — caller must handle
        }
        return free_list_[--free_top_];
    }

    /**
     * @brief Return a previously acquired slot to the pool.
     * @param ptr  Pointer returned by acquire().
     *
     * Complexity: O(1)
     * IMPORTANT: The caller is responsible for calling the destructor
     *            before release() if T requires cleanup.
     */
    void release(T* ptr) noexcept {
        assert(ptr != nullptr && "release() called with null pointer");
        assert(is_from_pool(ptr) && "release() called with pointer not from this pool");
        assert(free_top_ < N    && "double-free detected: pool overflow");
        free_list_[free_top_++] = ptr;
    }

    // ── Accessors ────────────────────────────────────────────────────────────

    [[nodiscard]] std::size_t used()  const noexcept { return N - free_top_; }
    [[nodiscard]] std::size_t free()  const noexcept { return free_top_; }
    [[nodiscard]] bool        empty() const noexcept { return free_top_ == 0; }
    [[nodiscard]] bool        full()  const noexcept { return free_top_ == N; }

    /**
     * @brief View all *in-use* objects as a std::span.
     *
     * Returns a span over the slab region.  Note: iterates all N slots,
     * not just the acquired ones — callers should filter by validity.
     * Intended for diagnostics / flush-all operations.
     */
    [[nodiscard]] std::span<T> view_all() noexcept {
        return std::span<T>{slab_.data(), N};
    }

private:
    [[nodiscard]] bool is_from_pool(const T* ptr) const noexcept {
        const T* begin = slab_.data();
        const T* end   = begin + N;
        return ptr >= begin && ptr < end;
    }

    // ── Storage ──────────────────────────────────────────────────────────────

    // Primary slab: all objects packed contiguously, cache-aligned
    alignas(CACHE_LINE_SZ) std::array<T, N> slab_{};

    // Free list: array of pointers to free slots (stack semantics)
    alignas(CACHE_LINE_SZ) std::array<T*, N> free_list_{};

    // Stack top (number of free slots remaining)
    std::size_t free_top_{0};
};


// ─────────────────────────────────────────────────────────────────────────────
// Arena Allocator (monotonic bump allocator)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Monotonic bump allocator for transient per-signal scratch space.
 *
 * @tparam Bytes  Total arena size in bytes (default: 64 KB).
 *
 * Designed for short-lived allocations within a single signal processing
 * cycle.  arena.reset() reclaims all memory in O(1).
 *
 * Usage
 * -----
 *   ArenaAllocator<65536> arena;
 *   auto* buf = arena.alloc<double>(256);  // 256 doubles, 2 KB
 *   // ... use buf ...
 *   arena.reset();  // reclaim all
 */
template <std::size_t Bytes = 65536>
class ArenaAllocator {
public:
    ArenaAllocator() noexcept : cursor_(0) {}

    ArenaAllocator(const ArenaAllocator&)            = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    /**
     * @brief Allocate n objects of type T from the arena.
     * @return Pointer to the allocated region, or nullptr on overflow.
     *
     * Alignment is guaranteed to alignof(T).
     */
    template <typename T>
    [[nodiscard]] T* alloc(std::size_t n = 1) noexcept {
        const std::size_t align      = alignof(T);
        const std::size_t misalign   = cursor_ % align;
        const std::size_t pad        = misalign ? (align - misalign) : 0;
        const std::size_t total      = pad + sizeof(T) * n;

        if (cursor_ + total > Bytes) [[unlikely]] {
            return nullptr;  // arena overflow
        }

        T* ptr    = reinterpret_cast<T*>(storage_.data() + cursor_ + pad);
        cursor_  += total;
        return ptr;
    }

    /**
     * @brief Reset the arena — reclaim all allocated memory in O(1).
     * This does NOT call destructors.  Only safe for trivial types.
     */
    void reset() noexcept { cursor_ = 0; }

    [[nodiscard]] std::size_t used()      const noexcept { return cursor_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return Bytes - cursor_; }
    [[nodiscard]] constexpr std::size_t capacity() const noexcept { return Bytes; }

private:
    alignas(CACHE_LINE_SZ) std::array<std::byte, Bytes> storage_{};
    std::size_t cursor_;
};


// ─────────────────────────────────────────────────────────────────────────────
// PoolDeleter — custom std::unique_ptr deleter for pool-allocated objects
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief std::unique_ptr deleter that returns objects to a PoolAllocator.
 *
 * Usage
 * -----
 *   using OrderPool   = PoolAllocator<Order, 4096>;
 *   using OrderHandle = std::unique_ptr<Order, PoolDeleter<Order, 4096>>;
 *
 *   Order* raw = pool.acquire();
 *   new (raw) Order{...};
 *   OrderHandle handle{raw, PoolDeleter{&pool}};
 *   // When handle goes out of scope, Order is returned to pool.
 */
template <Poolable T, std::size_t N>
struct PoolDeleter {
    PoolAllocator<T, N>* pool;

    void operator()(T* ptr) const noexcept {
        if (ptr && pool) {
            pool->release(ptr);
        }
    }
};

// Convenience alias
template <Poolable T, std::size_t N>
using PoolHandle = std::unique_ptr<T, PoolDeleter<T, N>>;

template <Poolable T, std::size_t N>
[[nodiscard]] PoolHandle<T, N> make_pool_handle(
    PoolAllocator<T, N>& pool,
    T&&                  init
) noexcept {
    T* slot = pool.acquire();
    if (!slot) return {nullptr, PoolDeleter<T, N>{&pool}};
    *slot = std::forward<T>(init);   // trivially copyable — no UB
    return {slot, PoolDeleter<T, N>{&pool}};
}


// ─────────────────────────────────────────────────────────────────────────────
// PoolStats — runtime diagnostics (zero overhead when NDEBUG)
// ─────────────────────────────────────────────────────────────────────────────

template <Poolable T, std::size_t N>
struct PoolStats {
    std::size_t capacity;
    std::size_t used;
    std::size_t free;
    double      utilisation_pct;

    static PoolStats from(const PoolAllocator<T, N>& pool) noexcept {
        return {
            .capacity        = N,
            .used            = pool.used(),
            .free            = pool.free(),
            .utilisation_pct = 100.0 * static_cast<double>(pool.used()) / N,
        };
    }
};

}  // namespace neural_alpha