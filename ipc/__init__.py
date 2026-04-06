"""neural_alpha.ipc — Inter-process communication layer."""
from ipc.bridge import IPCPublisher, generate_cpp_header, SHM_PATH, SIGNAL_SIZE

__all__ = ["IPCPublisher", "generate_cpp_header", "SHM_PATH", "SIGNAL_SIZE"]
