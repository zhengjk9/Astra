"""Feature extraction and scoped write-back for ViT classifier repair."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from shared.heuristics.common.selection import normalize_selection
from ..common.artifacts import write_json
from ..common.data import collate
from ..common.evaluation import device_for


@torch.inference_mode()
def extract_features(model, dataset, *, device="auto", batch_size=32):
    """Capture the final CLS embedding used as input to the linear classifier."""
    if not len(dataset) or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected nonempty dataset and positive batch size")
    target = device_for(device)
    previous = next(model.parameters()).device
    was_training = model.training
    features = np.empty((len(dataset), model.classifier.in_features), dtype=np.float32)
    labels = np.empty(len(dataset), dtype=np.int64)
    start = 0
    try:
        model.to(target).eval()
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate):
            end = start + len(batch["labels"])
            hidden = model.vit(pixel_values=batch["pixel_values"].to(target), return_dict=True)
            features[start:end] = hidden.last_hidden_state[:, 0].cpu().numpy()
            labels[start:end] = batch["labels"].numpy()
            start = end
    finally:
        model.to(previous).train(was_training)
    return features, labels


def head_masks(model, selection, parameters):
    head = {"classifier.weight": model.classifier.weight, "classifier.bias": model.classifier.bias}
    if selection is None and parameters is None:
        parameters = list(head)
    # Limit a blanket permission to the head before expanding it into indices.
    if isinstance(selection, dict) and selection.get("all") is True and "targets" not in selection:
        selection = dict(selection)
        del selection["all"]
        selection["targets"] = [
            {"parameter": name, "shape": list(p.shape), "all": True} for name, p in head.items()
        ]
    named = list(parameters or ())
    if isinstance(selection, dict) and isinstance(selection.get("targets"), list):
        named.extend(t.get("parameter") for t in selection["targets"] if isinstance(t, dict))
    if any(not isinstance(n, str) or n not in head for n in named):
        raise ValueError("birdnn_snes accepts only classifier.weight and classifier.bias")
    normalized = normalize_selection(model, selection, parameters=parameters)
    masks = {name: np.zeros(tuple(p.shape), dtype=bool) for name, p in head.items()}
    for t in normalized["targets"]:
        mask = masks[t["parameter"]]
        if t.get("all"):
            mask.fill(True)
        else:
            mask.flat[t["indices"]] = True
    return normalized, masks


def apply_head(model, weight, bias, chosen, allowed, radius):
    """Validate both tensors and then apply the localized classifier updates."""
    head = {"classifier.weight": model.classifier.weight, "classifier.bias": model.classifier.bias}
    selected = (head_masks(model, chosen, None)[1] if chosen["targets"]
                else {name: np.zeros_like(mask) for name, mask in allowed.items()})
    updated_count = 0
    max_delta = 0.0
    writes = []
    for (name, parameter), proposal in zip(head.items(), (weight, bias)):
        original = parameter.detach().cpu().numpy()
        proposal = np.asarray(proposal)
        mask = selected[name]
        if proposal.shape != original.shape or proposal.dtype != original.dtype:
            raise ValueError(f"Invalid {name} candidate")
        if not np.isfinite(proposal).all() or np.any(mask & ~allowed[name]):
            raise ValueError(f"Nonfinite candidate or localization outside the permitted {name} scope")
        if not np.array_equal(original[~mask].view(np.uint32), proposal[~mask].view(np.uint32)):
            raise ValueError(f"Candidate changed excluded elements of {name}")
        max_delta = max(max_delta, float(np.abs(np.subtract(proposal, original, dtype=np.float64)).max()))
        if max_delta > radius:
            raise ValueError(f"Candidate exceeds the specified search radius for {name}")
        updated_count += int(np.count_nonzero(original != proposal))
        indices = np.flatnonzero(mask)
        writes.append((parameter, indices, proposal.ravel()[indices]))
    with torch.no_grad():
        for parameter, indices, values in writes:
            parameter.view(-1).index_copy_(
                0, torch.as_tensor(indices, device=parameter.device),
                torch.as_tensor(values, device=parameter.device),
            )
    return {"updated_parameters": updated_count, "excluded_changes": 0, "max_abs_delta": max_delta}


def repair_head(root, model, processor, task, *, training_data, selection, parameters,
                batch_size, device, seed, radius, max_evaluations, config, objective):
    from .birdnn_snes import optimize_head

    permissions, allowed = head_masks(model, selection, parameters)
    write_json(root / "allowed_selection.json", permissions)
    train = (task.diagnostic_dataset(processor) if training_data == "diagnostic"
             else task.data.dataset("train", processor))
    train_x, train_y = extract_features(model, train, device=device, batch_size=batch_size)
    validation = task.data.dataset("validation", processor)
    val_x, val_y = extract_features(model, validation, device=device, batch_size=batch_size)
    # Give the optimizer copies so it cannot change the model before the scope audit.
    head = {"classifier.weight": model.classifier.weight, "classifier.bias": model.classifier.bias}
    initial = {name: p.detach().cpu().numpy().copy() for name, p in head.items()}
    weight, bias, report = optimize_head(
        train_x, train_y, val_x, val_y, initial["classifier.weight"], initial["classifier.bias"],
        allowed_weight=allowed["classifier.weight"], allowed_bias=allowed["classifier.bias"],
        radius=radius, max_evaluations=max_evaluations, seed=seed, config=config, objective=objective,
    )
    chosen = report["selection"]
    audit = apply_head(model, weight, bias, chosen, allowed, radius)
    write_json(root / "selection.json", chosen)
    write_json(root / "training_data.json", {"source": training_data, "ids": train.ids.tolist(),
                                             "augmentation": False})
    return {
        **report,
        "selection_policy": ("validation_ce_then_accuracy" if objective == "cross_entropy"
                             else "validation_accuracy_then_ce"),
        **audit,
        "train_count": len(train),
        "validation_count": len(validation),
    }
