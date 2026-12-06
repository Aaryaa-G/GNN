"""Train the dashboard's new EVT replacement on the available Ship/045 bins."""
from __future__ import annotations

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

from pixeldrift.evt_model import PixelDriftEVT
from train_snn_detector import load_training_data


CHECKPOINT_PATH = ROOT / "models" / "best_evt_model_v2.pth"
SEED = 42
EPOCHS = 100
BATCH_SIZE = 2
TEMPORAL_GROUPS = 10
IMAGE_SIZE = 128


def build_heatmaps(targets: torch.Tensor) -> torch.Tensor:
    axis = torch.arange(IMAGE_SIZE, dtype=torch.float32)
    y_grid, x_grid = torch.meshgrid(axis, axis, indexing="ij")
    heatmaps = []
    for x, y, width, height in targets.tolist():
        center_x = (x + width / 2) * IMAGE_SIZE
        center_y = (y + height / 2) * IMAGE_SIZE
        heatmaps.append(torch.exp(
            -((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2) / (2 * 2.0 ** 2)
        ))
    return torch.stack(heatmaps)


def build_windows(events: torch.Tensor, heatmaps: torch.Tensor):
    train_starts = range(len(events) - TEMPORAL_GROUPS - 9)
    validation_start = len(events) - TEMPORAL_GROUPS
    train_events = torch.stack([
        events[start:start + TEMPORAL_GROUPS] for start in train_starts
    ])
    train_heatmaps = torch.stack([
        heatmaps[start:start + TEMPORAL_GROUPS] for start in train_starts
    ])
    validation_events = events[validation_start:].unsqueeze(0)
    validation_heatmaps = heatmaps[validation_start:].unsqueeze(0)
    if not len(train_events) or validation_events.shape[1] != TEMPORAL_GROUPS:
        raise ValueError("Not enough labeled event bins to build EVT training windows.")
    return train_events, train_heatmaps, validation_events, validation_heatmaps


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    events, boxes = load_training_data()
    targets = build_heatmaps(boxes)
    train_events, train_heatmaps, validation_events, validation_heatmaps = build_windows(
        events, targets
    )
    loader = DataLoader(
        TensorDataset(train_events, train_heatmaps),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model_args = {
        "input_channels": 2,
        "image_size": IMAGE_SIZE,
        "patch_size": 8,
        "temporal_groups": TEMPORAL_GROUPS,
        "embed_dim": 128,
        "num_heads": 4,
        "num_layers": 4,
        "mlp_dim": 256,
        "dropout": 0.1,
    }
    model = PixelDriftEVT(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    bce = torch.nn.BCEWithLogitsLoss()
    mse = torch.nn.MSELoss()
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    print(
        f"Training new EVT on {len(train_events)} overlapping 10-bin windows; "
        "validating on the final held-out 10 bins."
    )
    print(f"Device: {device}; checkpoint: {CHECKPOINT_PATH}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_events, batch_heatmaps in loader:
            batch_events = batch_events.to(device)
            batch_heatmaps = batch_heatmaps.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_events).squeeze(2)
            loss = bce(logits, batch_heatmaps) + mse(
                torch.sigmoid(logits), batch_heatmaps
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_logits = model(validation_events.to(device)).squeeze(2)
            validation_loss = (
                bce(validation_logits, validation_heatmaps.to(device))
                + mse(torch.sigmoid(validation_logits), validation_heatmaps.to(device))
            ).item()
        scheduler.step(validation_loss)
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
        if epoch == 1 or epoch % 10 == 0 or epoch == best_epoch:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"validation BCE+MSE: {validation_loss:.6f}"
            )
        if epochs_without_improvement >= 25:
            print("Early stopping after 25 epochs without validation improvement.")
            break

    if best_state is None:
        raise RuntimeError("EVT training produced no validation checkpoint.")
    median_box_size = boxes[:, 2:].median(dim=0).values.tolist()
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": best_state,
        "loss": best_loss,
        "args": model_args,
        "box_size_normalized": median_box_size,
    }, CHECKPOINT_PATH)
    print(
        f"Saved trained replacement EVT (epoch={best_epoch}, "
        f"validation loss={best_loss:.6f}, median box size={median_box_size}): "
        f"{CHECKPOINT_PATH}"
    )


if __name__ == "__main__":
    main()
