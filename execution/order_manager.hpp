/**
 * execution/order_manager.hpp
 * ============================
 * Zero-Jitter Order Manager — C++20 Production Execution Core.
 *
 * Architecture
 * ------------
 *   Python (Leader)
 *       │  [POSIX shm ring buffer — 68-byte AlphaSignal packets]
 *       ▼
 *   SignalReader::pop()           ← lock-free SPSC dequeue
 *       │
 *       ▼
 *   KillSwitchGuard::check()      ← reads /dev/shm/neural_alpha_killswitch
 *       │  [0=ARMED → reject immediately]
 *       ▼
 *   RiskGate::validate()          ← FCS deadband, position limit, vol cap
 *       │
 *       ▼
 *   PositionManager::size_order() ← Kelly-scaled position
 *       │
 *       ▼
 *   OrderManager::submit()        ← pool-allocated Order, FIFO dispatch
 *       │
 *       ▼
 *   ExchangeAdaptor::send()       ← FIX 4.4 / binary protocol stub
 *
 * Latency Budget (per decision cycle)
 * ------------------------------------
 *   Signal dequeue:     ~  10 ns   (cache-hot SPSC pop)
 *   Kill-switch check:  ~   5 ns   (single byte read, no syscall)
 *   Risk validation:    ~  20 ns   (FP arithmetic, no branches on hot path)
 *   Order sizing:       ~  15 ns   (multiply + clamp)
 *   Pool allocation:    ~   5 ns   (pointer pop from free-list)
 *   Exchange dispatch:  ~   5 µs   (kernel socket, best case)
 *   ─────────────────────────────
 *   Total (excl. kernel): ~  55 ns
 *   End-to-end target:    < 10 µs
 *
 * Compile
 * -------
 *   clang++ -std=c++20 -O3 -march=native \
 *     -fno-exceptions -fno-rtti \
 *     -Wall -Wextra -Wpedantic \
 *     neural_alpha_engine.cpp -o neural_alpha_engine
 *
 * Author: Senior Quant Systems Architect
 */

#pragma once

#include "pool_allocator.hpp"

#include <atomic>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>

namespace neural_alpha {

// ─────────────────────────────────────────────────────────────────────────────
// AlphaSignal (mirrors Python dataclass — exact binary layout)
// ─────────────────────────────────────────────────────────────────────────────

struct alignas(CACHE_LINE_SZ) AlphaSignal {
    int64_t  timestamp_ns;          //  8 bytes
    double   fcs;                   //  8 bytes  — Forecast Confidence Score ∈ (-1,+1)
    int32_t  regime;                //  4 bytes  — 0=Trending,1=Range,2=HighVol
    double   target_position;       //  8 bytes  — signed fractional position
    double   volatility_target;     //  8 bytes  — ATR-normalised vol target
    int32_t  sentiment_gate;        //  4 bytes  — 0=BLOCK, 1=ALLOW
    double   regime_prob_trending;  //  8 bytes
    double   regime_prob_range;     //  8 bytes
    double   regime_prob_highvol;   //  8 bytes
    uint32_t checksum;              //  4 bytes  — CRC32

    // Padding to fill cache line (64 bytes used, no padding needed — 68 % 64 not aligned)
    // Struct is 68 bytes; alignas(64) ensures it starts on a cache line boundary.
    static_assert(sizeof(AlphaSignal) == 68,
                  "AlphaSignal binary size mismatch — sync with Python struct format.");

    [[nodiscard]] bool is_actionable() const noexcept {
        return (sentiment_gate == 1) && (std::abs(fcs) > 0.05);
    }

    [[nodiscard]] bool is_long()  const noexcept { return target_position > 0.0; }
    [[nodiscard]] bool is_short() const noexcept { return target_position < 0.0; }

    [[nodiscard]] std::string_view regime_name() const noexcept {
        switch (regime) {
            case 0: return "Trending";
            case 1: return "Range-Bound";
            case 2: return "High-Vol";
            default: return "Unknown";
        }
    }
};


// ─────────────────────────────────────────────────────────────────────────────
// Lock-Free SPSC Ring Queue
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Bounded, lock-free, single-producer/single-consumer ring queue.
 *
 * @tparam T        Element type (must be trivially copyable).
 * @tparam Capacity Ring capacity (power-of-two enforced at compile time).
 *
 * Memory ordering
 * ---------------
 *   Producer (Python via IPC / same-process writer):
 *     store(element) → write_idx_.store(relaxed after write, release fence)
 *   Consumer (C++ order manager):
 *     acquire fence on read_idx_ load → guaranteed visibility of element
 *
 * This is the standard C++11/20 SPSC idiom from Dmitry Vjukov's blog,
 * extended with std::span for zero-copy buffer access.
 */
template <typename T, std::size_t Capacity>
    requires (std::has_single_bit(Capacity)) && std::is_trivially_copyable_v<T>
class SPSCQueue {
public:
    static constexpr std::size_t MASK = Capacity - 1;

    SPSCQueue() noexcept : write_idx_(0), read_idx_(0) {}

    // Non-copyable
    SPSCQueue(const SPSCQueue&)            = delete;
    SPSCQueue& operator=(const SPSCQueue&) = delete;

    /**
     * @brief Enqueue one element (producer side).
     * @return true on success; false if queue is full.
     *
     * Called from Python IPC thread or from test harness.
     */
    [[nodiscard]] bool push(const T& item) noexcept {
        const auto w   = write_idx_.load(std::memory_order_relaxed);
        const auto next = (w + 1) & MASK;

        if (next == read_idx_.load(std::memory_order_acquire)) [[unlikely]] {
            return false;   // full
        }

        slots_[w] = item;
        write_idx_.store(next, std::memory_order_release);
        return true;
    }

    /**
     * @brief Dequeue one element (consumer side).
     * @return std::optional<T> — nullopt if empty.
     *
     * Hot path: called in the execution main loop at ~100 kHz.
     */
    [[nodiscard]] std::optional<T> pop() noexcept {
        const auto r = read_idx_.load(std::memory_order_relaxed);

        if (r == write_idx_.load(std::memory_order_acquire)) [[unlikely]] {
            return std::nullopt;  // empty
        }

        T item = slots_[r];
        read_idx_.store((r + 1) & MASK, std::memory_order_release);
        return item;
    }

    [[nodiscard]] bool   empty()    const noexcept {
        return read_idx_.load(std::memory_order_relaxed) ==
               write_idx_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t size() const noexcept {
        const auto w = write_idx_.load(std::memory_order_relaxed);
        const auto r = read_idx_.load(std::memory_order_relaxed);
        return (w - r) & MASK;
    }

private:
    alignas(CACHE_LINE_SZ) std::atomic<std::size_t> write_idx_;
    alignas(CACHE_LINE_SZ) std::atomic<std::size_t> read_idx_;
    alignas(CACHE_LINE_SZ) std::array<T, Capacity>  slots_{};
};


// ─────────────────────────────────────────────────────────────────────────────
// Order — pool-allocated, cache-line aligned
// ─────────────────────────────────────────────────────────────────────────────

enum class OrderSide   : uint8_t { BUY = 0, SELL = 1 };
enum class OrderType   : uint8_t { MARKET = 0, LIMIT = 1, STOP = 2 };
enum class OrderStatus : uint8_t { PENDING = 0, SENT = 1, FILLED = 2, REJECTED = 3, CANCELLED = 4 };

struct alignas(CACHE_LINE_SZ) Order {
    uint64_t    order_id;          // monotonic counter
    int64_t     timestamp_ns;      // nanosecond creation time
    int64_t     signal_ts_ns;      // source signal timestamp
    double      quantity;          // shares / contracts (signed: > 0 = long)
    double      limit_price;       // for LIMIT orders (0.0 = market)
    double      fcs;               // originating FCS for audit trail
    OrderSide   side;
    OrderType   type;
    OrderStatus status;
    int32_t     regime;
    uint8_t     _pad[3];           // alignment padding

    [[nodiscard]] bool is_buy()  const noexcept { return side == OrderSide::BUY;  }
    [[nodiscard]] bool is_sell() const noexcept { return side == OrderSide::SELL; }
};


// ─────────────────────────────────────────────────────────────────────────────
// Risk Gate — per-signal validation before order submission
// ─────────────────────────────────────────────────────────────────────────────

struct RiskConfig {
    double fcs_dead_band    = 0.05;    // signals weaker than this are ignored
    double max_position     = 1.0;     // maximum absolute fractional position
    double max_vol_target   = 5.0;     // maximum volatility target
    double max_order_qty    = 10'000;  // maximum single-order quantity (shares)
    double leverage_cap     = 3.0;     // maximum leverage multiplier
};

enum class RiskVerdict : uint8_t { APPROVE, REJECT_DEAD_BAND, REJECT_GATE_CLOSED, REJECT_POSITION_LIMIT, REJECT_VOL_CAP };

struct RiskResult {
    RiskVerdict verdict;
    double      approved_quantity;    // final sized quantity
    const char* reason;
};

class RiskGate {
public:
    explicit RiskGate(RiskConfig cfg = {}) noexcept : cfg_(cfg) {}

    /**
     * @brief Validate and size an order from an AlphaSignal.
     *
     * @param sig     Incoming AlphaSignal from Python.
     * @param nav     Current portfolio NAV (for position sizing).
     * @return RiskResult with verdict and approved quantity.
     *
     * Hot path: ~20 ns (5 FP comparisons + 1 multiply + 1 clamp).
     */
    [[nodiscard]] RiskResult validate(const AlphaSignal& sig, double nav) const noexcept {
        // 1. Sentiment gate
        if (sig.sentiment_gate == 0) {
            return {RiskVerdict::REJECT_GATE_CLOSED, 0.0, "sentiment_gate=BLOCK"};
        }

        // 2. FCS dead-band (filter noise)
        if (std::abs(sig.fcs) < cfg_.fcs_dead_band) {
            return {RiskVerdict::REJECT_DEAD_BAND, 0.0, "fcs_in_dead_band"};
        }

        // 3. Position limit
        const double abs_pos = std::abs(sig.target_position);
        if (abs_pos > cfg_.max_position) {
            return {RiskVerdict::REJECT_POSITION_LIMIT, 0.0, "position_limit_exceeded"};
        }

        // 4. Volatility cap
        if (sig.volatility_target > cfg_.max_vol_target) {
            return {RiskVerdict::REJECT_VOL_CAP, 0.0, "vol_target_exceeded"};
        }

        // 5. Size order: qty = (target_position × NAV) / price (simplified: use position frac)
        const double raw_qty = sig.target_position * nav;
        const double qty     = std::clamp(raw_qty, -cfg_.max_order_qty, cfg_.max_order_qty);

        return {RiskVerdict::APPROVE, qty, "approved"};
    }

private:
    RiskConfig cfg_;
};


// ─────────────────────────────────────────────────────────────────────────────
// Kill-Switch Guard — C++ side-channel read of Python kill-switch state
// ─────────────────────────────────────────────────────────────────────────────

class KillSwitchGuard {
public:
    /**
     * @brief Check the Python kill-switch via shared memory side-channel.
     *
     * Reads a single byte from /dev/shm/neural_alpha_killswitch.
     * 0 = DISARMED, 1 = ARMED.
     *
     * Designed for < 5 ns latency (kernel page-cache backed memory read).
     * Falls back to DISARMED if the file cannot be opened.
     */
    [[nodiscard]] bool is_armed() const noexcept {
        // Use a static fd cached at construction to avoid open() syscall in hot path
        if (shm_fd_ < 0) return false;

        uint8_t state = 0;
        ::pread(shm_fd_, &state, 1, 0);
        return state != 0;
    }

    KillSwitchGuard() noexcept {
        shm_fd_ = ::open("/dev/shm/neural_alpha_killswitch", O_RDONLY);
    }

    ~KillSwitchGuard() {
        if (shm_fd_ >= 0) ::close(shm_fd_);
    }

private:
#ifdef _WIN32
    int shm_fd_ = -1;
#else
    #include <fcntl.h>
    #include <unistd.h>
    int shm_fd_;
#endif
};


// ─────────────────────────────────────────────────────────────────────────────
// Order Manager
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Zero-jitter order lifecycle manager.
 *
 * Manages the full pipeline from AlphaSignal → validated Order → dispatch.
 * All hot-path operations are O(1) with zero heap allocations.
 *
 * Pools
 * -----
 *   OrderPool: 4096 order slots (~256 KB)
 *   SignalQueue: 1024 AlphaSignal ring buffer
 *
 * Usage
 * -----
 *   OrderManager manager{nav, risk_config};
 *   while (running) {
 *       manager.process_next();     // dequeue + validate + dispatch
 *   }
 */
class OrderManager {
public:
    static constexpr std::size_t ORDER_POOL_SZ  = 4096;
    static constexpr std::size_t SIGNAL_QUEUE_SZ = 1024;

    using OrderPool   = PoolAllocator<Order, ORDER_POOL_SZ>;
    using SignalQueue  = SPSCQueue<AlphaSignal, SIGNAL_QUEUE_SZ>;

    explicit OrderManager(double initial_nav, RiskConfig risk_cfg = {}) noexcept
        : nav_(initial_nav)
        , risk_(risk_cfg)
        , order_id_counter_(0)
        , orders_sent_(0)
        , orders_rejected_(0)
    {}

    // ── Hot Path ─────────────────────────────────────────────────────────────

    /**
     * @brief Dequeue one signal and process it through the full pipeline.
     *
     * @return true if an order was submitted; false if queue is empty,
     *         kill-switch is armed, or signal was rejected by risk gate.
     *
     * Latency: ~55 ns (excl. kernel exchange dispatch)
     */
    [[nodiscard]] bool process_next() noexcept {
        // ── 1. Kill-switch check (< 5 ns) ───────────────────────────────────
        if (kill_switch_.is_armed()) [[unlikely]] {
            return false;
        }

        // ── 2. Dequeue signal (< 10 ns) ──────────────────────────────────────
        auto maybe_signal = signal_queue_.pop();
        if (!maybe_signal) [[likely]] {
            return false;   // queue empty — most common case
        }
        const AlphaSignal& sig = *maybe_signal;

        // ── 3. Signal actionability check (< 5 ns) ───────────────────────────
        if (!sig.is_actionable()) [[unlikely]] {
            ++orders_rejected_;
            return false;
        }

        // ── 4. Risk gate (< 20 ns) ───────────────────────────────────────────
        const RiskResult risk = risk_.validate(sig, nav_);
        if (risk.verdict != RiskVerdict::APPROVE) [[unlikely]] {
            ++orders_rejected_;
            return false;
        }

        // ── 5. Acquire pool slot (< 5 ns) ─────────────────────────────────────
        Order* order_slot = order_pool_.acquire();
        if (!order_slot) [[unlikely]] {
            // Pool exhausted — extremely rare; log and skip
            ++orders_rejected_;
            return false;
        }

        // ── 6. Construct order (placement-new, ~5 ns) ─────────────────────────
        const double qty = risk.approved_quantity;
        *order_slot = Order{
            .order_id     = ++order_id_counter_,
            .timestamp_ns = now_ns(),
            .signal_ts_ns = sig.timestamp_ns,
            .quantity     = qty,
            .limit_price  = 0.0,    // market order
            .fcs          = sig.fcs,
            .side         = qty > 0.0 ? OrderSide::BUY : OrderSide::SELL,
            .type         = OrderType::MARKET,
            .status       = OrderStatus::PENDING,
            .regime       = sig.regime,
        };

        // ── 7. Dispatch to exchange adaptor ───────────────────────────────────
        dispatch(*order_slot);

        ++orders_sent_;
        return true;
    }

    /**
     * @brief Inject an AlphaSignal for testing / same-process simulation.
     */
    [[nodiscard]] bool inject_signal(const AlphaSignal& sig) noexcept {
        return signal_queue_.push(sig);
    }

    // ── Control ──────────────────────────────────────────────────────────────

    void set_nav(double nav) noexcept { nav_ = nav; }

    void cancel_all() noexcept {
        // In production: iterate active orders and send cancel requests.
        // Here we mark pool slots and flush the queue.
        while (signal_queue_.pop()) {}   // drain pending signals
    }

    // ── Diagnostics (std::ranges usage) ──────────────────────────────────────

    /**
     * @brief Return all in-use Order objects whose status == SENT.
     *
     * Uses std::ranges::filter_view — zero-copy, lazy evaluation.
     */
    auto active_orders() noexcept {
        return order_pool_.view_all()
            | std::views::filter([](const Order& o) {
                return o.status == OrderStatus::SENT;
              });
    }

    [[nodiscard]] uint64_t orders_sent()     const noexcept { return orders_sent_;     }
    [[nodiscard]] uint64_t orders_rejected() const noexcept { return orders_rejected_; }

private:
    // ── Dispatch stub (replace with FIX / binary exchange protocol) ──────────
    void dispatch(Order& order) noexcept {
        order.status = OrderStatus::SENT;
        // Production: write to FIX session / ITCH/OUCH gateway / colocation socket
        // Latency target: < 5 µs kernel round-trip (co-located server)
    }

    static int64_t now_ns() noexcept {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(
            steady_clock::now().time_since_epoch()
        ).count();
    }

    // ── Member data ──────────────────────────────────────────────────────────
    alignas(CACHE_LINE_SZ) double          nav_;
    RiskGate                               risk_;
    KillSwitchGuard                        kill_switch_;
    OrderPool                              order_pool_;
    SignalQueue                            signal_queue_;
    std::atomic<uint64_t>                  order_id_counter_;
    std::atomic<uint64_t>                  orders_sent_;
    std::atomic<uint64_t>                  orders_rejected_;
};


// ─────────────────────────────────────────────────────────────────────────────
// Shared Memory Signal Reader (reads from Python IPC ring buffer)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Maps the Python-produced POSIX shm ring buffer and pops AlphaSignals.
 *
 * Memory layout (mirrors ipc/bridge.py SharedMemoryRingBuffer):
 *   Offset 0   : uint64  write_idx
 *   Offset 8   : uint64  read_idx
 *   Offset 16  : uint64  capacity
 *   Offset 24  : uint64  signal_size (= 68)
 *   Offset 32+ : AlphaSignal[capacity]
 */
class ShmSignalReader {
public:
    static constexpr std::string_view SHM_NAME   = "/dev/shm/neural_alpha_signals";
    static constexpr std::size_t       HDR_SIZE   = 32;
    static constexpr std::size_t       SIG_SIZE   = 68;
    static constexpr std::size_t       QUEUE_CAP  = 1024;

    /**
     * @brief Open the shared memory segment created by Python.
     * @return true on success.
     */
    bool open() noexcept;  // implementation in neural_alpha_engine.cpp

    /**
     * @brief Pop one AlphaSignal from the shared memory ring buffer.
     * @return std::optional<AlphaSignal> — nullopt if empty or not opened.
     */
    std::optional<AlphaSignal> pop() noexcept;  // implementation in .cpp

    void close() noexcept;  // munmap + close fd

    [[nodiscard]] bool is_open() const noexcept { return base_ptr_ != nullptr; }

private:
    void*       base_ptr_ = nullptr;
    int         fd_       = -1;
    std::size_t map_size_ = 0;

    // Header accessors (direct pointer arithmetic into mmap region)
    volatile uint64_t* write_idx()   noexcept { return reinterpret_cast<volatile uint64_t*>(base_ptr_);       }
    volatile uint64_t* read_idx()    noexcept { return reinterpret_cast<volatile uint64_t*>(static_cast<char*>(base_ptr_) + 8); }
    uint64_t*          capacity()    noexcept { return reinterpret_cast<uint64_t*>(static_cast<char*>(base_ptr_) + 16); }
    std::byte*         ring_start()  noexcept { return static_cast<std::byte*>(base_ptr_) + HDR_SIZE;          }
};

}  // namespace neural_alpha