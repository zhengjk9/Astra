"""Independent GPU Adam training; no VectorProblem, radius or candidate scoring."""

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path

import torch

from .parameters import SelectedParameters

DEFAULTS = {"steps": 1000, "learning_rate": 0.001, "betas": [0.9, 0.999],
            "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False, "log_interval": 10}


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Adam config must be a JSON object")
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown Adam config keys: {', '.join(sorted(map(str, unknown)))}")
    result = deepcopy({**DEFAULTS, **config})
    for key in ("steps", "log_interval"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "eps", "weight_decay"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if value < 0 or (key != "weight_decay" and value == 0):
            raise ValueError(f"Invalid {key}")
        result[key] = float(value)
    betas = result["betas"]
    if (not isinstance(betas, (list, tuple)) or len(betas) != 2 or
            any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not 0 <= v < 1 for v in betas)):
        raise ValueError("betas must contain two finite numbers in [0, 1)")
    result["betas"] = [float(v) for v in betas]
    if not isinstance(result["amsgrad"], bool):
        raise ValueError("amsgrad must be boolean")
    return result


def _to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: _to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, tuple):
        return tuple(_to_device(value, device) for value in batch)
    if isinstance(batch, list):
        return [_to_device(value, device) for value in batch]
    return batch


@dataclass
class AdamResult:
    model: torch.nn.Module
    selection: dict
    summary: dict
    config: dict
    history: list

    def to_dict(self):
        return {"algorithm": "adam", "config": self.config, "summary": self.summary, "history": self.history}


class AdamTraining:
    """Validated, single-use training plan. Only preparation copies model state."""

    def __init__(self, starting_model, *, selection=None, parameters=None, config=None, device="cuda"):
        self.config = validate_config({} if config is None else config)
        self.scope = SelectedParameters(starting_model, selection=selection, parameters=parameters, device=device)
        self._started = False

    def run(self, batches, loss_fn, *, log_path=None, on_step=None):
        """Minimize loss_fn(model, batch), returning the final iterate on GPU.

        batches may be re-iterable (cycled after each epoch) or a sufficiently
        long iterator. Tensor leaves are moved to the selected GPU. The callback
        must return a differentiable scalar without changing model state/mode.
        """
        if self._started:
            raise ValueError("AdamTraining is single-use; create a new plan for another starting point")
        if not callable(loss_fn):
            raise ValueError("loss_fn must be callable")
        if on_step is not None and not callable(on_step):
            raise ValueError("on_step must be callable")
        iterator = iter(batches)
        self._started = True
        scope, config = self.scope, self.config
        optimizer = torch.optim.Adam(scope.coordinates, lr=config["learning_rate"], betas=tuple(config["betas"]),
                                     eps=config["eps"], weight_decay=config["weight_decay"],
                                     amsgrad=config["amsgrad"], capturable=True, foreach=False)
        history = []
        path = None if log_path is None else Path(log_path)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        with torch.enable_grad():
            for step in range(1, config["steps"] + 1):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(batches)
                    try:
                        batch = next(iterator)
                    except StopIteration as error:
                        raise ValueError("Empty or exhausted one-shot batches; supply re-iterable data or enough batches") from error
                batch = _to_device(batch, scope.device)
                scope.model.zero_grad(set_to_none=True)
                optimizer.zero_grad(set_to_none=True)
                versions = scope.versions()
                loss = loss_fn(scope.model, batch)
                if (not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point()
                        or loss.device != scope.device or not loss.requires_grad):
                    raise ValueError("loss_fn must return a differentiable scalar CUDA tensor on the training device")
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                if scope.versions() != versions or any(module.training for module in scope.model.modules()):
                    raise ValueError("loss_fn modified model parameters, buffers or eval mode")
                scope.gather_gradients()
                optimizer.step()
                scope.write_back()
                if on_step is not None:
                    versions = scope.versions()
                    with torch.no_grad():
                        on_step(step, scope.model)
                    if scope.versions() != versions or any(m.training for m in scope.model.modules()):
                        raise ValueError("on_step modified model state or eval mode")
                if step == 1 or step % config["log_interval"] == 0 or step == config["steps"]:
                    record = {"step": step, "batch_loss_before_update": float(loss.detach())}
                    history.append(record)
                    if path is not None:
                        with path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(record, allow_nan=False) + "\n")
        changes = scope.finish()
        summary = {"algorithm": "adam", "steps_completed": config["steps"], "device": str(scope.device),
                   "dimension": scope.dimension, "selection_policy": "final_training_step",
                   "last_batch_loss_before_update": history[-1]["batch_loss_before_update"], **changes}
        return AdamResult(scope.model, deepcopy(scope.selection), summary, deepcopy(config), history)


def optimize(starting_model, batches, loss_fn, *, selection=None, parameters=None, config=None,
             device="cuda", log_path=None, on_step=None):
    """External model + independent subset + differentiable loss, without bounds."""
    return AdamTraining(starting_model, selection=selection, parameters=parameters, config=config,
                        device=device).run(batches, loss_fn, log_path=log_path, on_step=on_step)
