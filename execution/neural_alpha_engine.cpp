/**
 * execution/neural_alpha_engine.cpp
 * ====================================
 * Neural-Alpha HFT Execution Engine — Main Binary.
 *
 * Entry Point for the C++20 execution subsystem.
 *
 * Responsibilities
 * ----------------
 *   1. Map the POSIX shared memory ring buffer (Python → C++ IPC).
 *   2. Spin the main execution loop at < 10 µs per cycle.
 *   3. Monitor the kill-switch IPC byte — halt on ARMED state.
 *   4. Log order events via a lock-free ring to a background writer thread.
 *   5. Expose a UDP heartbeat (port 9999) for monitoring dashboards.
 *   6. Graceful shutdown on SIGTERM / SIGINT.
 *
 * Compile
 * -------
 *   clang++ -std=c++20 -O3 -march=native \
 *           -fno-exceptions -fno-rtti     \
 *           -Wall -Wextra                  \
 *           neural_alpha_engine.cpp -o neural_alpha_engine
 *
 * Run
 * ---
 *   ./neural_alpha_engine --nav 1000000 --dry-run
 *
 * Author: Senior Quant Systems Architect
 */

#include "order_manager.hpp"
#include "pool_allocator.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <iostream>
#include <optional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace neural_alpha {

// ─────────────────────────────────────────────────────────────────────────────
// Graceful Shutdown
// ─────────────────────────────────────────────────────────────────────────────

static std::atomic<bool> g_running{true};

static void signal_handler(int sig) noexcept {
    if (sig == SIGTERM || sig == SIGINT) {
        g_running.store(false, std::memory_order_release);
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// ShmSignalReader — implementation
// ─────────────────────────────────────────────────────────────────────────────

bool ShmSignalReader::open() noexcept {
    const char* shm_path = "/dev/shm/neural_alpha_signals";

    fd_ = ::open(shm_path, O_RDWR);
    if (fd_ < 0) {
        std::fprintf(stderr, "[ShmSignalReader] open() failed: %s\n", std::strerror(errno));
        return false;
    }

    // Determine size: header + queue capacity * signal size
    map_size_ = HDR_SIZE + QUEUE_CAP * SIG_SIZE;

    base_ptr_ = ::mmap(nullptr, map_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (base_ptr_ == MAP_FAILED) {
        std::fprintf(stderr, "[ShmSignalReader] mmap() failed: %s\n", std::strerror(errno));
        ::close(fd_);
        fd_       = -1;
        base_ptr_ = nullptr;
        return false;
    }

    // Advise kernel: sequential access pattern for ring buffer
    ::madvise(base_ptr_, map_size_, MADV_SEQUENTIAL);

    std::fprintf(stdout, "[ShmSignalReader] Mapped %zu bytes from %s\n", map_size_, shm_path);
    return true;
}

std::optional<AlphaSignal> ShmSignalReader::pop() noexcept {
    if (!base_ptr_) [[unlikely]] return std::nullopt;

    const uint64_t w = *write_idx();
    const uint64_t r = *read_idx();

    if (r == w) return std::nullopt;   // queue empty

    const uint64_t cap  = *capacity();
    const uint64_t slot = r % cap;
    const std::byte* src = ring_start() + slot * SIG_SIZE;

    AlphaSignal sig{};
    std::memcpy(&sig, src, SIG_SIZE);

    // Advance read index (visible to Python producer)
    __atomic_store_n(reinterpret_cast<volatile uint64_t*>(
                        static_cast<char*>(base_ptr_) + 8),
                     r + 1,
                     __ATOMIC_RELEASE);

    return sig;
}

void ShmSignalReader::close() noexcept {
    if (base_ptr_ && base_ptr_ != MAP_FAILED) {
        ::munmap(base_ptr_, map_size_);
        base_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// Lock-Free Log Ring (background writer thread)
// ─────────────────────────────────────────────────────────────────────────────

struct LogEntry {
    int64_t  timestamp_ns;
    uint64_t order_id;
    double   fcs;
    double   qty;
    char     regime_name[16];
    char     verdict[16];
};

static SPSCQueue<LogEntry, 8192> g_log_queue;
static std::atomic<bool>          g_log_running{true};

static void log_writer_thread() {
    FILE* f = std::fopen("logs/execution.log", "a");
    if (!f) f = stderr;

    while (g_log_running.load(std::memory_order_relaxed)) {
        auto maybe = g_log_queue.pop();
        if (maybe) {
            const auto& e = *maybe;
            std::fprintf(f,
                "{\"ts_ns\":%ld,\"order_id\":%lu,\"fcs\":%.6f,"
                "\"qty\":%.2f,\"regime\":\"%s\",\"verdict\":\"%s\"}\n",
                e.timestamp_ns, e.order_id, e.fcs, e.qty,
                e.regime_name, e.verdict);
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    std::fflush(f);
    if (f != stderr) std::fclose(f);
}


// ─────────────────────────────────────────────────────────────────────────────
// Heartbeat (UDP broadcast for monitoring)
// ─────────────────────────────────────────────────────────────────────────────

struct HeartbeatPayload {
    int64_t  timestamp_ns;
    uint64_t orders_sent;
    uint64_t orders_rejected;
    uint8_t  kill_switch_armed;
    uint8_t  queue_depth;
};

static int g_hb_sock = -1;

static void init_heartbeat_socket() noexcept {
    g_hb_sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    // Bind / connect to monitoring endpoint in production
    // Omitted here for brevity — production code uses lo:9999
}


// ─────────────────────────────────────────────────────────────────────────────
// Main Execution Loop
// ─────────────────────────────────────────────────────────────────────────────

struct EngineConfig {
    double  nav         = 1'000'000.0;
    bool    dry_run     = false;
    int     spin_sleep_ns = 1'000;     // 1 µs sleep when queue is empty
};

int run_engine(const EngineConfig& cfg) {
    std::fprintf(stdout,
        "═══════════════════════════════════════════════════\n"
        "  Neural-Alpha HFT Execution Engine v1.0\n"
        "  NAV: $%.0f  |  Mode: %s\n"
        "═══════════════════════════════════════════════════\n",
        cfg.nav,
        cfg.dry_run ? "DRY-RUN" : "LIVE"
    );

    // ── Register signal handlers ─────────────────────────────────────────────
    ::signal(SIGTERM, signal_handler);
    ::signal(SIGINT,  signal_handler);

    // ── Open IPC shared memory ───────────────────────────────────────────────
    ShmSignalReader shm_reader;
    if (!shm_reader.open()) {
        std::fprintf(stderr,
            "[Engine] WARNING: SHM not available — running in loopback test mode.\n"
        );
    }

    // ── Initialise order manager ─────────────────────────────────────────────
    RiskConfig risk_cfg{
        .fcs_dead_band  = 0.05,
        .max_position   = 1.0,
        .max_vol_target = 5.0,
        .max_order_qty  = cfg.dry_run ? 0.0 : 10'000.0,  // dry-run: zero qty
        .leverage_cap   = 3.0,
    };
    OrderManager manager{cfg.nav, risk_cfg};

    // ── Start background log writer ───────────────────────────────────────────
    std::thread log_thread(log_writer_thread);

    // ── Kill-switch guard ─────────────────────────────────────────────────────
    KillSwitchGuard ks_guard;

    // ── Statistics ────────────────────────────────────────────────────────────
    uint64_t   loop_count       = 0;
    uint64_t   signals_injected = 0;
    const auto start_time       = std::chrono::steady_clock::now();

    std::fprintf(stdout, "[Engine] Main loop started.\n");

    // ─────────────────────────────────────────────────────────────────────────
    // HOT LOOP
    // ─────────────────────────────────────────────────────────────────────────
    while (g_running.load(std::memory_order_relaxed)) [[likely]] {
        ++loop_count;

        // ── 1. Kill-switch global check ───────────────────────────────────────
        if (ks_guard.is_armed()) [[unlikely]] {
            std::fprintf(stdout, "[Engine] ⛔ Kill-switch ARMED. Cancelling all orders.\n");
            manager.cancel_all();
            // Busy-wait until disarmed or shutdown
            while (g_running.load() && ks_guard.is_armed()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            continue;
        }

        // ── 2. Read from SHM ring buffer ──────────────────────────────────────
        if (shm_reader.is_open()) {
            auto maybe_sig = shm_reader.pop();
            if (maybe_sig) {
                manager.inject_signal(*maybe_sig);
                ++signals_injected;
            }
        }

        // ── 3. Process next signal from internal queue ─────────────────────────
        const bool order_sent = manager.process_next();

        // ── 4. Log order event (non-blocking) ─────────────────────────────────
        if (order_sent) [[unlikely]] {
            LogEntry entry{
                .timestamp_ns = 0,   // populated by order_manager in production
                .order_id     = manager.orders_sent(),
                .fcs          = 0.0,
                .qty          = 0.0,
            };
            std::strncpy(entry.verdict, "SENT", sizeof(entry.verdict));
            g_log_queue.push(entry);   // non-blocking: drop if log queue full
        }

        // ── 5. Heartbeat every 10K loops ─────────────────────────────────────
        if ((loop_count % 10'000) == 0) [[unlikely]] {
            const auto now    = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(now - start_time).count();

            std::fprintf(stdout,
                "[Engine] t=%.1fs  loops=%lu  sent=%lu  rejected=%lu  sig_in=%lu\n",
                secs,
                loop_count,
                manager.orders_sent(),
                manager.orders_rejected(),
                signals_injected
            );
        }

        // ── 6. Yield when idle (configurable spin-sleep) ──────────────────────
        if (!order_sent) {
            if (cfg.spin_sleep_ns > 0) {
                std::this_thread::sleep_for(std::chrono::nanoseconds(cfg.spin_sleep_ns));
            } else {
                std::this_thread::yield();   // busy spin mode
            }
        }
    }

    // ── Shutdown ─────────────────────────────────────────────────────────────
    std::fprintf(stdout, "[Engine] Shutdown initiated.\n");

    manager.cancel_all();
    shm_reader.close();

    g_log_running.store(false, std::memory_order_release);
    log_thread.join();

    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_time
    ).count();

    std::fprintf(stdout,
        "═══════════════════════════════════════════════════\n"
        "  Shutdown complete.\n"
        "  Runtime:    %.2f seconds\n"
        "  Loops:      %lu\n"
        "  Orders sent:     %lu\n"
        "  Orders rejected: %lu\n"
        "═══════════════════════════════════════════════════\n",
        elapsed,
        loop_count,
        manager.orders_sent(),
        manager.orders_rejected()
    );

    return 0;
}

}  // namespace neural_alpha


// ─────────────────────────────────────────────────────────────────────────────
// main()
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    neural_alpha::EngineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg == "--dry-run") {
            cfg.dry_run = true;
        } else if (arg == "--nav" && i + 1 < argc) {
            cfg.nav = std::atof(argv[++i]);
        } else if (arg == "--spin" && i + 1 < argc) {
            cfg.spin_sleep_ns = std::atoi(argv[++i]);
        } else if (arg == "--help") {
            std::fprintf(stdout,
                "Usage: neural_alpha_engine [options]\n"
                "  --nav <float>    Portfolio NAV in USD (default: 1000000)\n"
                "  --dry-run        No orders sent (zero quantity)\n"
                "  --spin <ns>      Idle spin sleep nanoseconds (default: 1000)\n"
            );
            return 0;
        }
    }

    return neural_alpha::run_engine(cfg);
}