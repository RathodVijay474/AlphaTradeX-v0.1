"""neural_alpha.alpha — Signal intelligence layer."""
from alpha.signal_contract import AlphaSignal, Regime, SIGNAL_SIZE
from alpha.signal_generator import SignalGenerator, SignalGeneratorConfig

__all__ = ["AlphaSignal", "Regime", "SIGNAL_SIZE", "SignalGenerator", "SignalGeneratorConfig"]
