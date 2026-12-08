from __future__ import annotations

from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from model import FABLoc

from .. import print_progress
from ..common import (
    atomic_torch_save,
    seed_all,
    train_joint_epoch,
    train_normal_warmup_epoch,
    write_csv,
    write_json,
)
from .data import WhoWhenTrainDataset, collate_train, load_all_splits
from .evaluator import evaluate_samples

REPORT_METRICS = ("Step-Acc", "Agent-Acc", "ASS")


def selection_tuple(row, epoch):
    ass = row["ASS"]
    return (
        float(row["Step-Acc"]),
        float(row["Agent-Acc"]),
        -float(0.0 if ass is None else ass),
        float(row["localization_net_gain"]),
        -int(epoch),
    )


def update_selection_tracker(tracker, row, epoch, early_active) -> bool:
    current = selection_tuple(row, epoch)
    primary = float(row["Step-Acc"])
    best_primary = tracker.get("primary")
    best_tuple = tuple(tracker["tuple"]) if tracker.get("tuple") is not None else None
    primary_improved = best_primary is None or primary > float(best_primary) + 1e-12
    exact_tie = best_primary is not None and abs(primary - float(best_primary)) <= 1e-12
    tie_improved = exact_tie and best_tuple is not None and current > best_tuple
    checkpoint_improved = tracker.get("epoch") is None or primary_improved or tie_improved

    # Only a Step-Acc improvement resets patience after selection begins.
    if tracker.get("epoch") is None or primary_improved:
        tracker["wait"] = 0
    elif early_active:
        tracker["wait"] = int(tracker.get("wait", 0)) + 1

    if checkpoint_improved:
        tracker["tuple"] = list(current)
        tracker["primary"] = primary
        tracker["epoch"] = int(epoch)

    return checkpoint_improved


def early_stopping_reached(tracker, patience, early_active):
    return early_active and tracker["wait"] >= patience


def make_loader(samples, cfg, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        WhoWhenTrainDataset(samples),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        collate_fn=collate_train,
        generator=generator,
        num_workers=0,
    )


def run(seed, cfg, output_root):
    seed_all(seed)
    output_root = Path(output_root)
    runtime = output_root / "runtime" / f"seed_{seed}"
    checkpoints = output_root / "checkpoints" / f"seed_{seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_all_splits(cfg)
    test_samples = splits["test"]
    model = FABLoc(cfg).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    loader = make_loader(splits["train"], cfg, seed)
    threshold = float(cfg["evaluation"]["threshold"])
    threshold_label = f"{threshold:.2f}" if round(threshold, 2) == threshold else str(threshold)
    checkpoint = checkpoints / f"best_t{threshold_label}.pth"
    curve = []

    for epoch in range(1, int(cfg["training"]["normal_warmup_epochs"]) + 1):
        value = train_normal_warmup_epoch(model, loader, cfg, device, optimizer)
        curve.append(
            {
                "seed": seed,
                "phase": "normal_warmup",
                "epoch": epoch,
                "normal_loss": value,
                "total_loss": value,
                "routing": "normal_warmup",
            }
        )
        write_csv(runtime / "training_curve.csv", curve)
        print_progress(epoch, phase="normal_warmup")

    tracker = {"tuple": None, "primary": None, "epoch": None, "wait": 0}
    early_stopping_start = int(cfg["training"]["joint_warmup_epochs"]) + 1
    patience = int(cfg["training"]["patience"])
    max_joint_epochs = int(cfg["training"]["max_joint_epochs"])
    stop_epoch = 0
    early_stopped = False
    for epoch in range(1, max_joint_epochs + 1):
        train_row = train_joint_epoch(model, loader, cfg, device, optimizer, epoch)
        metrics = evaluate_samples(model, test_samples, device, threshold)
        early_active = epoch >= early_stopping_start
        if update_selection_tracker(tracker, metrics, epoch, early_active):
            atomic_torch_save(
                checkpoint,
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "seed": seed,
                    "best_epoch": epoch,
                    "monitor_threshold": threshold,
                    "best_metric_name": "Step-Acc",
                    "best_metric_value": float(metrics["Step-Acc"]),
                    "metrics_at_best": metrics,
                },
            )
        curve.append(
            {
                "seed": seed,
                "phase": "joint",
                "joint_epoch": epoch,
                **train_row,
                f"t{threshold_label}_Step-Acc": metrics["Step-Acc"],
                f"t{threshold_label}_best_Step-Acc": tracker["primary"],
                f"t{threshold_label}_epochs_since_improvement": tracker["wait"],
            }
        )
        stop_epoch = epoch
        early_stopped = early_stopping_reached(tracker, patience, early_active)
        write_csv(runtime / "training_curve.csv", curve)
        print_progress(
            epoch, best_epoch=tracker["epoch"],
            **{name: metrics[name] for name in REPORT_METRICS},
        )
        if early_stopped:
            break

    if not checkpoint.exists() or tracker["epoch"] is None:
        raise RuntimeError("No best checkpoint was selected")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    best_epoch = int(payload["best_epoch"])
    metrics = evaluate_samples(model, test_samples, device, threshold)
    summary = {
        "seed": seed,
        "config": cfg,
        "stop_epoch": stop_epoch,
        "early_stopped": early_stopped,
        "train_count": len(splits["train"]),
        "test_count": len(test_samples),
        "threshold": threshold,
        "best_epoch": best_epoch,
        **metrics,
    }
    write_json(runtime / "completed.json", summary)
    return summary
