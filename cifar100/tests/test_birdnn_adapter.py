import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cifar100.common.data import collate
from cifar100.common.model import load_checkpoint
from cifar100.run import main


def test_birdnn_features_reproduce_head_logits(task):
    from cifar100.heuristics.birdnn_adapter import extract_features
    model, processor = task.starting_model()
    dataset = task.diagnostic_dataset(processor)
    # Use a nonconstant head so comparing logits actually checks the cached features.
    with torch.no_grad():
        model.classifier.weight.normal_()
    features, labels = extract_features(model, dataset, device="cpu", batch_size=2)
    batch = next(iter(DataLoader(dataset, batch_size=len(dataset), collate_fn=collate)))
    with torch.no_grad():
        direct = model(pixel_values=batch["pixel_values"]).logits
        cached = model.classifier(torch.from_numpy(features))
    torch.testing.assert_close(cached, direct)
    np.testing.assert_array_equal(labels, batch["labels"].numpy())


def test_birdnn_cli_scoped_frozen_result(task, tmp_path):
    scope = {"format": "heuristics.selection.v1", "targets": [
        {"parameter": "classifier.weight", "shape": [100, 24], "indices": [0, 1, 24, 25]},
        {"parameter": "classifier.bias", "shape": [100], "indices": [0, 1]},
    ]}
    scope_path, cfg_path = tmp_path / "scope.json", tmp_path / "config.json"
    scope_path.write_text(json.dumps(scope))
    cfg_path.write_text(json.dumps({"population": 4, "top_k": 4}))
    output = tmp_path / "out"
    assert main(["--method", "heuristics", "--algorithm", "birdnn_snes",
                 "--task", str(task.root), "--output", str(output), "--device", "cpu",
                 "--selection", str(scope_path), "--algorithm-config", str(cfg_path),
                 "--max-evaluations", "11"]) == 0
    assert json.loads((output / "state.json").read_text())["status"] == "completed"
    initial, _ = load_checkpoint(output / "starting_model")
    winner, _ = load_checkpoint(output / "model")
    targets = json.loads((output / "selection.json").read_text())["targets"]
    eligible = {t["parameter"]: set(t["indices"]) for t in scope["targets"]}
    selected = {t["parameter"]: set(t["indices"]) for t in targets}
    for name, positions in selected.items():
        assert positions <= eligible[name]
    for name, tensor in initial.state_dict().items():
        delta = tensor.flatten() != winner.state_dict()[name].flatten()
        assert set(delta.nonzero().flatten().tolist()) <= selected.get(name, set())
    summary = json.loads((output / "summary.json").read_text())
    assert summary["best"]["accuracy"] >= summary["baseline"]["accuracy"]
    assert summary["best"]["count"] == len(task.data.ids("validation"))
    assert summary["evaluations"] <= 11
    assert (output / "frozen.json").is_file()


def test_birdnn_rejects_backbone_scope(tiny_model):
    from cifar100.heuristics.birdnn_adapter import head_masks
    model, _ = tiny_model
    with pytest.raises(ValueError, match="classifier"):
        head_masks(model, None, ["vit.embeddings.cls_token"])
