"""Application-facing process-lifetime model manager.

Inference adapters stay independent from HTTP. This is the single place routes and
services obtain the warmed, verified AASIST-L and Silero runtime.
"""

from app.inference.runtime import InferenceRuntime


class ModelManager(InferenceRuntime):
    """Named model boundary for one verified, process-lifetime runtime."""
