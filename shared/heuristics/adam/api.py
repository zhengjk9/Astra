"""Public handoff API for independent GPU Adam training."""

from .optimizer import AdamResult, AdamTraining, optimize as optimize_weights

__all__ = ["AdamResult", "AdamTraining", "optimize_weights"]
