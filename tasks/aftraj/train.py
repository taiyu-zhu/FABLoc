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
from .data import CacheDataset, collate, load_split
from .evaluator import evaluate_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_METRICS = ("Exact-F1", "ASS", "FAR")


def make_loader(rows, cfg, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        CacheDataset(rows),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        collate_fn=collate,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def threshold_tag(threshold):
    return f"t{str(threshold).replace('.', 'p')}"


def save_best(path, model, run_metadata, epoch, metrics, threshold):
    atomic_torch_save(
        path,
        {
            **run_metadata,
            "model_state_dict": model.state_dict(),
            "best_epoch": epoch,
            "threshold": threshold,
            "best_metric_name": "Exact-F1",
            "best_metric_value": float(metrics["Exact-F1"]),
            "metrics": metrics,
        },
    )


def run(seed, cfg, output_root):
    train_dir = (PROJECT_ROOT / cfg["data"]["default_train_dir"]).resolve()
    test_dir = (PROJECT_ROOT / cfg["data"]["default_test_dir"]).resolve()
    run_metadata = {
        "config": cfg,
        "seed": int(seed),
        "train_dir": str(train_dir),
        "test_dir": str(test_dir),
    }
    output_root = Path(output_root)
    seed_dir = output_root / "runtime" / f"seed_{seed}"
    checkpoint_dir = output_root / "checkpoints" / f"seed_{seed}"
    summary_path = seed_dir / "completed.json"
    threshold = float(cfg["evaluation"]["threshold"])
    tag = threshold_tag(threshold)
    checkpoint = checkpoint_dir / f"best_by_test_exact_f1_{tag}.pth"

    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = load_split(train_dir)
    test_rows = load_split(test_dir)
    model = FABLoc(cfg).to(device)
    training = cfg["training"]
    optimizer = AdamW(
        model.parameters(),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    loader = make_loader(train_rows, cfg, seed)
    training_curve = []

    for epoch in range(1, int(training["normal_warmup_epochs"]) + 1):
        value = train_normal_warmup_epoch(model, loader, cfg, device, optimizer)
        training_curve.append(
            {
                "seed": seed,
                "phase": "normal_warmup",
                "epoch": epoch,
                "normal_loss": value,
                "total_loss": value,
            }
        )
        write_csv(seed_dir / "training_curve.csv", training_curve)
        print_progress(epoch, phase="normal_warmup")

    best_metric = -1.0
    best_epoch = None
    early_stop_wait = 0
    early_stopped = False
    stop_epoch = 0
    early_stopping_start = int(training["joint_warmup_epochs"]) + 1
    min_delta = float(training["min_delta"])
    patience = int(training["patience"])
    for epoch in range(1, int(training["max_joint_epochs"]) + 1):
        train_row = train_joint_epoch(model, loader, cfg, device, optimizer, epoch)
        current = evaluate_model(model, test_rows, device, threshold)
        current_exact_f1 = float(current["Exact-F1"])
        if current_exact_f1 > best_metric + min_delta:
            best_metric = current_exact_f1
            best_epoch = epoch
            early_stop_wait = 0
            save_best(checkpoint, model, run_metadata, epoch, current, threshold)
        elif epoch >= early_stopping_start:
            early_stop_wait += 1
        training_curve.append(
            {
                "seed": seed,
                "phase": "joint",
                "joint_epoch": epoch,
                **train_row,
                f"test_Exact-F1_{tag}": current["Exact-F1"],
                f"best_Exact-F1_{tag}": best_metric,
                "epochs_since_improvement": early_stop_wait,
            }
        )
        stop_epoch = epoch
        early_stopped = epoch >= early_stopping_start and early_stop_wait >= patience
        write_csv(seed_dir / "training_curve.csv", training_curve)
        print_progress(
            epoch, best_epoch=best_epoch,
            **{name: current[name] for name in REPORT_METRICS},
        )
        if early_stopped:
            break

    if not checkpoint.exists() or best_epoch is None:
        raise RuntimeError("No best checkpoint was selected")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    metrics = evaluate_model(model, test_rows, device, threshold, by_domain=True)
    summary = {
        **run_metadata,
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "early_stopped": early_stopped,
        "threshold": threshold,
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "checkpoint": str(checkpoint),
        **metrics,
    }
    write_json(summary_path, summary)
    return summary
