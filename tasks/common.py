from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import localization_loss, normal_prediction_loss, trigger_loss


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_normal_warmup_epoch(model, loader, cfg, device, optimizer):
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        content = batch["content_seq"].to(device)
        labels = batch["mistake_labels"].to(device)
        mask = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(content, mask)
        loss = normal_prediction_loss(outputs, labels, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["gradient_clip"]))
        optimizer.step()
        total += float(loss.detach()) * content.size(0)
        count += content.size(0)
    return total / max(count, 1)


def train_joint_epoch(model, loader, cfg, device, optimizer, joint_epoch):
    training = cfg["training"]
    model.train()
    sums = {
        "trigger_loss": 0.0,
        "normal_loss": 0.0,
        "localization_loss": 0.0,
        "total_loss": 0.0,
    }
    count = 0
    route = None
    for batch in loader:
        content = batch["content_seq"].to(device)
        labels = batch["mistake_labels"].to(device)
        mask = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(content, mask)
        normal = normal_prediction_loss(outputs, labels, mask)
        trigger = trigger_loss(outputs, labels, mask, gamma=training["gamma"])
        localization, route = localization_loss(model, outputs, labels, mask, cfg, joint_epoch)
        total = (
            trigger
            + training["lambda_norm"] * normal
            + float(training["lambda_localize"]) * localization
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
        optimizer.step()
        n = content.size(0)
        count += n
        sums["trigger_loss"] += float(trigger.detach()) * n
        sums["normal_loss"] += float(normal.detach()) * n
        sums["localization_loss"] += float(localization.detach()) * n
        sums["total_loss"] += float(total.detach()) * n
    row = {key: value / max(count, 1) for key, value in sums.items()}
    row["routing"] = route
    return row


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def atomic_torch_save(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
