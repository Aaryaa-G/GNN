"""Train the supplied SNNDetector on the available Ship/045 event bins."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parent
sys.path.insert(
    0, str(REPOSITORY_ROOT / "maritime-surveillance-web-application" / "backend")
)

from pixeldrift.snn_model import SNNDetector


VOXEL_PATH = ROOT / "ship_045_event_dataset" / "3_voxel_grid" / "ship_045_voxel_grid.npy"
TIME_BINS_PATH = ROOT / "ship_045_event_dataset" / "4_time_bins" / "ship_045_time_bins.csv"
MANIFEST_PATH = ROOT / "event_maritime" / "built_dvs" / "manifest.json"
CHECKPOINT_PATH = ROOT / "models" / "snn_ship_detector.pth"
SEED = 42
EPOCHS = 300
BATCH_SIZE = 8
PATIENCE = 60


def load_training_data() -> tuple[torch.Tensor, torch.Tensor]:
    for path in (VOXEL_PATH, TIME_BINS_PATH, MANIFEST_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required SNN training input is missing: {path}")

    voxels = np.load(VOXEL_PATH).astype(np.float32, copy=False)
    with TIME_BINS_PATH.open(newline="", encoding="utf-8") as time_file:
        bins = list(csv.DictReader(time_file))
    with MANIFEST_PATH.open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    sequence = next(
        (item for item in manifest["sequences"] if item["name"] == "ship_045"),
        None,
    )
    if sequence is None:
        raise ValueError(f"ship_045 annotations are missing from {MANIFEST_PATH}")
    samples = sequence["samples"]
    if voxels.shape != (len(bins), 2, 128, 128):
        raise ValueError(
            f"Expected one 2x128x128 SNN voxel per time bin; got {voxels.shape} "
            f"for {len(bins)} bins."
        )
    if not samples or not bins:
        raise ValueError("SNN voxel bins and ship_045 annotations must be non-empty.")

    last_time = float(bins[-1]["end_time_us"])
    last_frame_id = max(int(sample["frame_id"]) for sample in samples)
    inputs, targets = [], []
    for voxel, event_bin in zip(voxels, bins):
        bin_center = (
            float(event_bin["start_time_us"]) + float(event_bin["end_time_us"])
        ) / 2
        matching_frame = 1 + int(round(bin_center / last_time * (last_frame_id - 1)))
        sample = min(samples, key=lambda item: abs(int(item["frame_id"]) - matching_frame))
        boxes = sample["boxes"]
        if not boxes:
            raise ValueError(
                f"No ship_045 annotation for time bin {event_bin['bin_id']} "
                f"(nearest frame {sample['frame_id']})."
            )
        x1, y1, x2, y2 = boxes[0]
        inputs.append(voxel)
        targets.append([
            x1 / sequence["native_w"],
            y1 / sequence["native_h"],
            (x2 - x1) / sequence["native_w"],
            (y2 - y1) / sequence["native_h"],
        ])

    return (
        torch.from_numpy(np.asarray(inputs, dtype=np.float32)),
        torch.tensor(targets, dtype=torch.float32),
    )


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    events, targets = load_training_data()
    indices = np.random.default_rng(SEED).permutation(len(events))
    split = max(1, int(0.8 * len(indices)))
    train_indices = torch.from_numpy(indices[:split].copy())
    validation_indices = torch.from_numpy(indices[split:].copy())
    train_data = TensorDataset(events[train_indices], targets[train_indices])
    validation_data = TensorDataset(
        events[validation_indices], targets[validation_indices]
    )
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE)

    model = SNNDetector().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.SmoothL1Loss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Training SNN on {len(train_data)} bins; validating on {len(validation_data)}.")
    print(f"Device: {device}; checkpoint: {CHECKPOINT_PATH}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_events, batch_targets in train_loader:
            batch_events = batch_events.unsqueeze(1).to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_events)[:, 0]
            loss = criterion(predictions, batch_targets)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        predictions_all, targets_all = [], []
        with torch.inference_mode():
            for batch_events, batch_targets in validation_loader:
                predictions = model(batch_events.unsqueeze(1).to(device))[:, 0]
                validation_loss += criterion(
                    predictions, batch_targets.to(device)
                ).item() * len(batch_events)
                predictions_all.append(predictions.cpu())
                targets_all.append(batch_targets)
        validation_loss /= len(validation_data)
        validation_mae = (
            torch.cat(predictions_all) - torch.cat(targets_all)
        ).abs().mean(dim=0)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1
        if epoch % 25 == 0 or epoch == 1 or epoch == best_epoch:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | validation SmoothL1: {validation_loss:.6f} "
                f"| xywh MAE: {[round(float(value), 4) for value in validation_mae]}"
            )
        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without improvement.")
            break

    if best_state is None:
        raise RuntimeError("SNN training produced no validation checkpoint.")
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CHECKPOINT_PATH)
    print(
        f"Saved best validation checkpoint (epoch={best_epoch}, "
        f"loss={best_loss:.6f}): {CHECKPOINT_PATH}"
    )


if __name__ == "__main__":
    main()
