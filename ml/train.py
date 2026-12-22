"""Train on explicitly authorized paired NPZ samples with source-group holdout."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import os
import tempfile
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from ml.dataset import PairedGlyphDataset
from ml.model import StyleGlyphNet


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + destination.name + '.', suffix='.tmp', dir=str(destination.parent))
    os.close(descriptor)
    return Path(temporary)


def _atomic_torch_save(payload, destination):
    destination = Path(destination)
    temporary = _temporary_path(destination)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(content, destination):
    destination = Path(destination)
    temporary = _temporary_path(destination)
    try:
        temporary.write_text(content, encoding='utf-8')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def grouped_split_indices(records, validation_fraction=0.1, seed=2026):
    """Split by source_id so crops from one source cannot leak across train/validation."""
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    groups = {}
    for index, record in enumerate(records):
        group = str(record.get("source_id") or record.get("file") or f"sample-{index}")
        groups.setdefault(group, []).append(index)
    names = sorted(groups)
    if len(names) < 2:
        raise ValueError("at least two distinct source_id groups are required for leakage-safe validation")
    rng = random.Random(seed)
    rng.shuffle(names)
    validation_count = min(len(names) - 1, max(1, round(len(names) * validation_fraction)))
    validation_groups = set(names[:validation_count])
    train_indices = [i for name, indices in groups.items() if name not in validation_groups for i in indices]
    validation_indices = [i for name, indices in groups.items() if name in validation_groups for i in indices]
    return train_indices, validation_indices


def _loss(model, loader, device):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for batch in loader:
            style = batch["style_rgb"].to(device)
            mask = batch["glyph_mask"].to(device)
            target = batch["target_rgb"].to(device)
            prediction = model(style, mask)
            total += float(((prediction - target).abs() * (0.15 + 0.85 * mask)).mean())
    return total / max(len(loader), 1)


def train(manifest, output, epochs=20, batch_size=8, learning_rate=2e-4, device="auto",
          validation_fraction=0.1, base_channels=32):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if base_channels < 8 or base_channels > 256 or base_channels % 8:
        raise ValueError("base_channels must be a multiple of 8 between 8 and 256")
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dataset = PairedGlyphDataset(manifest)
    train_indices, val_indices = grouped_split_indices(dataset.records, validation_fraction)
    train_set, val_set = Subset(dataset, train_indices), Subset(dataset, val_indices)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    model = StyleGlyphNet(base_channels=base_channels).to(selected)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    best_val = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            style = batch["style_rgb"].to(selected)
            mask = batch["glyph_mask"].to(selected)
            target = batch["target_rgb"].to(selected)
            prediction = model(style, mask)
            loss = ((prediction - target).abs() * (0.15 + 0.85 * mask)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        train_loss = total / max(len(train_loader), 1)
        val_loss = _loss(model, val_loader, selected)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_ids = sorted({str(record.get("source_id") or record.get("file")) for record in dataset.records})
    manifest_hash = _sha256(manifest)
    training = {"epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                "device": selected, "samples": len(dataset), "train_samples": len(train_set),
                "validation_samples": len(val_set), "train_source_groups": len({dataset.records[i].get("source_id") or dataset.records[i].get("file") for i in train_indices}),
                "validation_source_groups": len({dataset.records[i].get("source_id") or dataset.records[i].get("file") for i in val_indices}),
                "split_strategy": "source_id_group_holdout", "history": history,
                "best_validation_loss": best_val,
                "training_manifest_sha256": manifest_hash,
                "training_source_ids": source_ids}
    checkpoint_payload = {"schema": "styleglyph.checkpoint.v1", "model": model.state_dict(),
                          "model_config": {"base_channels": base_channels}, "training": training,
                          "status": "trained_experimental_checkpoint"}
    _atomic_torch_save(checkpoint_payload, destination)
    report = {"schema": "styleglyph.training-report.v1", "checkpoint": destination.name,
              **training,
              "warning": "Validation is source-group held out, but synthetic validation loss is not evidence of real-world style-transfer quality."}
    report_path = destination.with_suffix(destination.suffix + ".json")
    _atomic_write_text(json.dumps(report, indent=2) + "\n", report_path)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="checkpoints/styleglyph-experimental.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    saved = train(args.manifest, args.output, args.epochs, args.batch_size, args.learning_rate,
                  args.device, args.validation_fraction, args.base_channels)
    print(f"Saved experimental checkpoint: {saved}")


if __name__ == "__main__":
    main()
