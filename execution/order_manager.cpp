/**
 * execution/order_manager.cpp
 * ============================
 * OrderManager — additional implementation / integration harness.
 *
 * The bulk of OrderManager and SPSCQueue are header-only (in order_manager.hpp).
 * This file provides:
 *   1. A standalone integration test / smoke-test harness (compiled with -DTEST).
 *   2. A FIX 4.4 stub adaptor showing the exchange dispatch hook.
 *   3. A UDP heartbeat emitter for monitoring dashboards.
 *
 * Build targets
 * -------------
 *   Production binary   : build via CMakeLists.txt (neural_alpha_engine)
 *   Smoke test          : clang++ -std=c++20 -O2 -DTEST order_manager.cpp -o om_test
 *
 * Author: Senior Quant Systems Architect
 */

#include "order_manager.hpp"
#include "spsc_queue.hpp"
#include "pool_allocator.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#ifdef __linux__
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace neural_alpha {

// ─────────────────────────────────────────────────────────────────────────────
// FIX 4.4 Stub Adaptor
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Minimal FIX 4.4 NewOrderSingle serialiser.
 *
 * In production, replace with a fully featured FIX engine (e.g. QuickFIX/N,
 * Chronicle FIX, or a custom binary protocol adaptor for co-located venues).
 *
 * Latency target: < 500 ns for serialisation; < 5 µs for kernel socket send.
 */
class FIXAdaptor {
public:
    static constexpr int  FIX_PORT      = 9878;
    static constexpr char FIX_VERSION[] = "FIX.4.4";

    FIXAdaptor() noexcept : sock_fd_(-1) {}

    ~FIXAdaptor() {
#ifdef __linux__
        if (sock_fd_ >= 0) ::close(sock_fd_);
#endif
    }

    bool connect(const char* host = "127.0.0.1", int port = FIX_PORT) noexcept {
#ifdef __linux__
        sock_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sock_fd_ < 0) return false;

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, host, &addr.sin_addr);

        const int ret = ::connect(sock_fd_,
            reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        return ret == 0;
#else
        (void)host; (void)port;
        return false;   // non-Linux stub
#endif
    }

    /**
     * @brief Serialise and send a NewOrderSingle (35=D) message.
     *
     * @param order  Validated, pool-allocated order from OrderManager.
     * @param symbol Trading symbol (e.g. "AAPL").
     * @return true if send succeeded.
     */
    bool send_new_order(const Order& order, const char* symbol = "AAPL") noexcept {
        // Build minimal FIX 4.4 NewOrderSingle
        char buf[512];
        const char side_char = order.is_buy() ? '1' : '2';
        const int  qty_int   = static_cast<int>(std::abs(order.quantity));

        int len = std::snprintf(buf, sizeof(buf),
            "8=%s\x01"          // BeginString
            "35=D\x01"          // MsgType = NewOrderSingle
            "49=NeuralAlpha\x01"// SenderCompID
            "56=EXCHANGE\x01"   // TargetCompID
            "11=%lu\x01"        // ClOrdID
            "55=%s\x01"         // Symbol
            "54=%c\x01"         // Side: 1=Buy 2=Sell
            "38=%d\x01"         // OrderQty
            "40=1\x01"          // OrdType: 1=Market
            "59=0\x01"          // TimeInForce: 0=Day
            "10=000\x01",       // CheckSum (stub: 000)
            FIX_VERSION,
            static_cast<unsigned long>(order.order_id),
            symbol,
            side_char,
            qty_int
        );

        if (len <= 0 || sock_fd_ < 0) return false;

#ifdef __linux__
        return ::send(sock_fd_, buf, static_cast<std::size_t>(len), MSG_NOSIGNAL) > 0;
#else
        std::fprintf(stdout, "[FIXAdaptor DRY-RUN] %.*s\n", len, buf);
        return true;
#endif
    }

private:
    int sock_fd_;
};


// ─────────────────────────────────────────────────────────────────────────────
// UDP Heartbeat Emitter
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Broadcast a compact JSON heartbeat over UDP for monitoring dashboards.
 *
 * Monitoring dashboard (e.g. Grafana + telegraf UDP input) listens on port 9999.
 */
class UDPHeartbeat {
public:
    static constexpr int UDP_PORT = 9999;

    UDPHeartbeat() noexcept : sock_(-1) {
#ifdef __linux__
        sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ >= 0) {
            addr_.sin_family      = AF_INET;
            addr_.sin_port        = htons(UDP_PORT);
            addr_.sin_addr.s_addr = INADDR_BROADCAST;
            int bcast = 1;
            ::setsockopt(sock_, SOL_SOCKET, SO_BROADCAST, &bcast, sizeof(bcast));
        }
#endif
    }

    ~UDPHeartbeat() {
#ifdef __linux__
        if (sock_ >= 0) ::close(sock_);
#endif
    }

    void emit(
        uint64_t orders_sent,
        uint64_t orders_rejected,
        bool     kill_switch_armed,
        uint8_t  queue_depth
    ) noexcept {
        char buf[256];
        const int64_t ts = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();

        int len = std::snprintf(buf, sizeof(buf),
            R"({"ts_ns":%ld,"sent":%lu,"rejected":%lu,"ks":%d,"q":%u})",
            ts, orders_sent, orders_rejected,
            static_cast<int>(kill_switch_armed), queue_depth
        );

#ifdef __linux__
        if (sock_ >= 0 && len > 0) {
            ::sendto(sock_, buf, static_cast<std::size_t>(len), 0,
                reinterpret_cast<sockaddr*>(&addr_), sizeof(addr_));
        }
#else
        (void)len;
#endif
    }

private:
#ifdef __linux__
    int             sock_;
    sockaddr_in     addr_{};
#else
    int             sock_ = -1;
#endif
};


// ─────────────────────────────────────────────────────────────────────────────
// Standalone smoke test (compiled with -DTEST)
// ─────────────────────────────────────────────────────────────────────────────

#ifdef TEST
static void run_smoke_test() {
    std::fprintf(stdout, "═══ OrderManager Smoke Test ═══\n");

    constexpr double TEST_NAV = 500'000.0;
    RiskConfig       rcfg{.fcs_dead_band = 0.05, .max_position = 1.0,
                         .max_vol_target = 5.0, .max_order_qty = 10'000};
    OrderManager     om{TEST_NAV, rcfg};

    // ── Test 1: actionable LONG signal ───────────────────────────────────
    AlphaSignal long_sig{
        .timestamp_ns         = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count()),
        .fcs                  = 0.75,
        .regime               = 0,    // Trending
        .target_position      = 0.50,
        .volatility_target    = 1.5,
        .sentiment_gate       = 1,    // ALLOW
        .regime_prob_trending = 0.78,
        .regime_prob_range    = 0.14,
        .regime_prob_highvol  = 0.08,
        .checksum             = 0,
    };
    assert(om.inject_signal(long_sig));
    const bool sent1 = om.process_next();
    assert(sent1);
    std::fprintf(stdout, "  [PASS] Actionable LONG signal → order sent\n");
    assert(om.orders_sent() == 1);
    assert(om.orders_rejected() == 0);

    // ── Test 2: dead-band signal (FCS too small) ──────────────────────────
    AlphaSignal weak_sig = long_sig;
    weak_sig.fcs              = 0.02;   // below dead-band
    weak_sig.target_position  = 0.02;
    assert(om.inject_signal(weak_sig));
    const bool sent2 = om.process_next();
    assert(!sent2);
    std::fprintf(stdout, "  [PASS] Dead-band signal → correctly rejected\n");
    assert(om.orders_rejected() == 1);

    // ── Test 3: sentiment gate BLOCK ─────────────────────────────────────
    AlphaSignal blocked_sig = long_sig;
    blocked_sig.sentiment_gate = 0;   // BLOCK
    assert(om.inject_signal(blocked_sig));
    const bool sent3 = om.process_next();
    assert(!sent3);
    std::fprintf(stdout, "  [PASS] Blocked sentiment gate → correctly rejected\n");

    // ── Test 4: SHORT signal ──────────────────────────────────────────────
    AlphaSignal short_sig = long_sig;
    short_sig.fcs             = -0.60;
    short_sig.target_position = -0.40;
    assert(om.inject_signal(short_sig));
    const bool sent4 = om.process_next();
    assert(sent4);
    std::fprintf(stdout, "  [PASS] Actionable SHORT signal → order sent\n");
    assert(om.orders_sent() == 2);

    // ── Test 5: SPSC queue ordering ────────────────────────────────────────
    SPSCQueue<int, 8> q;
    assert(q.push(1) && q.push(2) && q.push(3));
    assert(q.size() == 3);
    assert(*q.pop() == 1);
    assert(*q.pop() == 2);
    assert(*q.pop() == 3);
    assert(q.empty());
    std::fprintf(stdout, "  [PASS] SPSC queue ordering correct\n");

    // ── Test 6: PoolAllocator ─────────────────────────────────────────────
    PoolAllocator<Order, 16> pool;
    assert(pool.free() == 16);
    Order* o1 = pool.acquire();
    Order* o2 = pool.acquire();
    assert(o1 != nullptr && o2 != nullptr && o1 != o2);
    assert(pool.used() == 2);
    pool.release(o1);
    pool.release(o2);
    assert(pool.free() == 16);
    std::fprintf(stdout, "  [PASS] PoolAllocator acquire/release correct\n");

    std::fprintf(stdout,
        "═══ All smoke tests passed ═══\n"
        "  orders_sent=%lu  orders_rejected=%lu\n",
        om.orders_sent(), om.orders_rejected()
    );
}

int main() {
    run_smoke_test();
    return 0;
}
#endif  // TEST

}  // namespace neural_alpha
