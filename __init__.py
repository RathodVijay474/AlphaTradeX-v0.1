"""
neural_alpha — Autonomous Quant Desk v1.0
==========================================
Full lifecycle: Signal Generation → Backtest Validation → C++ Execution.

Modules
-------
  alpha       : Feature engineering, regime detection, ensemble forecast, signal generation
  backtest    : Vectorised backtester, WFO, Monte Carlo simulator
  ipc         : Python→C++ shared memory IPC bridge
  risk        : Kill-switch, correlation monitor, Monte Carlo risk, preflight protocol
  analytics   : Dashboard and reporting
  execution   : C++20 order manager, pool allocator, SPSC queue (compiled separately)
"""
__version__ = "1.0.0"
__author__  = "Senior Quant Systems Architect"
