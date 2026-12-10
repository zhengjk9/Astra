"""GPU coordinates for selected elements, with no numerical search bounds."""

import torch

from ..common.selection import normalize_selection, parameter_schema, selection_digest
from ..common.space import SUPPORTED_DTYPES, _check_storage, _copy_model, _equal, model_state_digest


def resolve_device(device="cuda"):
    if device == "auto":
        device = "cuda"
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("Adam device must be cuda or cuda:<index>") from error
    if resolved.type != "cuda":
        raise ValueError("Adam requires a CUDA GPU; CPU training is not supported")
    if not torch.cuda.is_available():
        raise ValueError("Adam requires CUDA-enabled PyTorch and an available GPU; "
                         "this checkout provides .venv-qwen/bin/python")
    index = torch.cuda.current_device() if resolved.index is None else resolved.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable")
    return torch.device("cuda", index)


class SelectedParameters:
    """Only compact selected coordinates are passed to torch.optim.Adam.

    The model computes normal gradients on GPU; gradients at selected positions
    are gathered into the optimizer coordinates and only those positions are
    written back. Adam moments and weight decay cannot reach excluded elements.
    Half precision weights use float32 optimizer coordinates/moments.
    """

    def __init__(self, starting_model, *, selection=None, parameters=None, device="cuda"):
        self.device = resolve_device(device)
        if not isinstance(starting_model, torch.nn.Module):
            raise TypeError("starting_model must be an nn.Module with loaded weights")
        _check_storage(starting_model)
        self.selection = normalize_selection(starting_model, selection, parameters=parameters)
        self.initial = _copy_model(starting_model).cpu().eval()
        self.starting_digest = model_state_digest(self.initial)
        self.model = _copy_model(self.initial).to(self.device).eval()
        if parameter_schema(self.model) != self.selection["schema"]:
            raise ValueError("Device transfer changed parameter names/shapes/tied aliases")
        self.original_grad_flags = {name: p.requires_grad for name, p in self.initial.named_parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)
            p.grad = None
        self.entries = []
        named = dict(self.model.named_parameters())
        for target in self.selection["targets"]:
            name = target["parameter"]
            parameter = named[name]
            if parameter.dtype not in SUPPORTED_DTYPES or not torch.isfinite(parameter).all():
                raise ValueError(f"Selected parameter must be finite real floating weights: {name}")
            indices = (torch.arange(parameter.numel(), device=self.device) if target.get("all")
                       else torch.tensor(target["indices"], dtype=torch.long, device=self.device))
            dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
            coordinate = torch.nn.Parameter(parameter.detach().reshape(-1)[indices].to(dtype).clone())
            parameter.requires_grad_(True)
            self.entries.append((name, parameter, indices, coordinate))
        self.coordinates = [entry[3] for entry in self.entries]
        self.dimension = sum(p.numel() for p in self.coordinates)

    def versions(self):
        # No full-model host transfer per training step. Detect ordinary in-place
        # mutation/replacement by the trusted loss callback, including buffers.
        return [(kind, name, id(tensor), tensor._version)
                for kind, tensors in (("parameter", self.model.named_parameters()),
                                      ("buffer", self.model.named_buffers()))
                for name, tensor in tensors]

    def gather_gradients(self):
        connected = False
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for name, parameter, indices, coordinate in self.entries:
            if parameter.grad is None:
                coordinate.grad = None  # Match Adam's skip semantics for unused parameters.
                continue
            if parameter.grad.is_sparse:
                raise ValueError(f"Adam requires dense gradients: {name}; disable sparse gradients in the model")
            coordinate.grad = parameter.grad.detach().reshape(-1)[indices].to(coordinate.dtype)
            finite &= torch.isfinite(coordinate.grad).all()
            connected = True
        if not connected:
            raise ValueError("Loss has no gradient connection to any selected parameter")
        if not finite.item():
            raise ValueError("Nonfinite gradient at selected weights")

    @torch.no_grad()
    def write_back(self):
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for _, parameter, indices, coordinate in self.entries:
            values = coordinate.to(parameter.dtype)
            finite &= torch.isfinite(values).all() & torch.isfinite(coordinate).all()
            if parameter.is_contiguous():
                parameter.view(-1).index_copy_(0, indices, values)
            else:
                flat = parameter.detach().reshape(-1).clone()
                flat.index_copy_(0, indices, values)
                parameter.copy_(flat.reshape(parameter.shape))
        if not finite.item():
            raise ValueError("Adam produced nonfinite weights; reduce learning rate or rescale the loss")

    def finish(self):
        """Audit all excluded state once, then return the trained GPU model."""
        if parameter_schema(self.model) != self.selection["schema"]:
            raise ValueError("Parameter schema/aliases changed during training")
        chosen = {name: indices.cpu() for name, _, indices, _ in self.entries}
        current = dict(self.model.named_parameters())
        changed, delta_squared = 0, 0.0
        for name, original in self.initial.named_parameters():
            value = current[name].detach().cpu()
            if value.dtype != original.dtype:
                raise ValueError(f"Parameter dtype changed: {name}")
            mask = torch.ones(original.numel(), dtype=torch.bool)
            if name in chosen:
                mask[chosen[name]] = False
                delta = value.reshape(-1)[~mask].double() - original.detach().reshape(-1)[~mask].double()
                changed += int(torch.count_nonzero(delta))
                delta_squared += float(delta.square().sum())
            if not _equal(original.detach().reshape(-1)[mask], value.reshape(-1)[mask]):
                raise ValueError(f"Unselected parameter elements changed: {name}")
            current[name].grad = None
            current[name].requires_grad_(self.original_grad_flags[name])
        before, after = dict(self.initial.named_buffers()), dict(self.model.named_buffers())
        if set(before) != set(after) or any(not _equal(value, after[name]) for name, value in before.items()):
            raise ValueError("Model buffers changed during training")
        return {"changed_parameters": changed, "delta_l2": delta_squared ** 0.5}

    def metadata(self):
        return {"representation": "absolute_weights", "bounds": None, "dimension": self.dimension,
                "selection_sha256": selection_digest(self.selection),
                "starting_state_sha256": self.starting_digest,
                "parameters": [{"name": name, "shape": list(parameter.shape), "count": coordinate.numel(),
                                "model_dtype": str(parameter.dtype), "optimizer_dtype": str(coordinate.dtype)}
                               for name, parameter, _, coordinate in self.entries]}
