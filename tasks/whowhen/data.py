from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class WhoWhenSample:
    sample_id: str
    length: int
    mistake_step: int
    mistake_agent: int
    step_agent_ids: list[int]
    content_features: torch.Tensor


def resolve_package_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = resolve_package_path(path)
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def _load_content_tensor(
    source_pt_path: str, expected_length: int, expected_dim: int
) -> torch.Tensor:
    payload = torch.load(resolve_package_path(source_pt_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "content_features" not in payload:
        raise ValueError(f"Missing content_features in {source_pt_path}")
    content = torch.as_tensor(payload["content_features"], dtype=torch.float32).clone()
    if tuple(content.shape) != (expected_length, expected_dim):
        raise ValueError(f"Bad content shape {tuple(content.shape)} for {source_pt_path}")
    if not torch.isfinite(content).all():
        raise ValueError(f"Non-finite content_features in {source_pt_path}")
    return content


def read_step_labels(row: dict[str, Any]) -> tuple[int, int, int, list[int]]:
    length = row.get("length")
    mistake_step = row.get("mistake_step_json")
    mistake_agent = row.get("mistake_agent")
    step_agent_ids = row.get("step_agent_ids")
    if (
        type(length) is not int or length < 1
        or type(mistake_step) is not int or not 0 <= mistake_step < length
        or not isinstance(step_agent_ids, list) or len(step_agent_ids) != length
        or any(type(agent_id) is not int or agent_id < 0 for agent_id in step_agent_ids)
        or type(mistake_agent) is not int or mistake_agent not in step_agent_ids
    ):
        raise ValueError(f"Invalid step metadata for {row.get('sample_id')}")
    return length, mistake_step, mistake_agent, step_agent_ids


def manifest_row_to_sample(row: dict[str, Any], expected_dim: int = 128) -> WhoWhenSample:
    length, mistake_step, mistake_agent, step_agent_ids = read_step_labels(row)
    return WhoWhenSample(
        sample_id=str(row["sample_id"]),
        length=length,
        mistake_step=mistake_step,
        mistake_agent=mistake_agent,
        step_agent_ids=step_agent_ids,
        content_features=_load_content_tensor(str(row["source_pt_path"]), length, expected_dim),
    )


def load_all_splits(cfg: dict[str, Any]) -> dict[str, list[WhoWhenSample]]:
    data_cfg = cfg["data"]
    # The upstream test pool is divided into FABLoc train and test splits.
    rows = read_jsonl(data_cfg["pool_manifest"])
    source_type = str(data_cfg["pool_filter"]["source_type"])
    split = str(data_cfg["pool_filter"]["split"])
    pool = [
        row
        for row in rows
        if str(row.get("source_type")) == source_type and str(row.get("split")) == split
    ]
    expected = data_cfg["expected_counts"]
    if len(pool) != int(expected["pool"]):
        raise AssertionError(f"Pool count mismatch: {len(pool)} != {expected['pool']}")
    by_id = {str(row["sample_id"]): row for row in pool}
    if len(by_id) != len(pool):
        raise AssertionError("Duplicate sample IDs in the fixed pool")
    split_manifest = json.loads(
        resolve_package_path(data_cfg["split_manifest"]).read_text(encoding="utf-8")
    )
    subset_split = split_manifest.get(source_type, split_manifest)
    train_ids = [str(value) for value in subset_split["train_ids"]]
    test_ids = [str(value) for value in subset_split["test_ids"]]
    if len(train_ids) != int(expected["train"]) or len(test_ids) != int(expected["test"]):
        raise AssertionError(f"Bad split sizes: {len(train_ids)}/{len(test_ids)}")
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise AssertionError("Duplicate sample IDs in the train or test split")
    if set(train_ids) & set(test_ids):
        raise AssertionError("Train/test overlap")
    if set(train_ids) | set(test_ids) != set(by_id):
        raise AssertionError("Split does not partition the fixed pool")
    dim = int(cfg["model"]["content_dim"])
    return {
        "train": [manifest_row_to_sample(by_id[sample_id], dim) for sample_id in train_ids],
        "test": [manifest_row_to_sample(by_id[sample_id], dim) for sample_id in test_ids],
    }


class WhoWhenTrainDataset(Dataset):
    def __init__(self, samples: list[WhoWhenSample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return {
            "content_seq": sample.content_features,
            "mistake_step": sample.mistake_step,
            "length": sample.length,
        }


def collate_train(batch):
    batch_size = len(batch)
    max_len = max(int(row["length"]) for row in batch)
    dim = int(batch[0]["content_seq"].shape[-1])
    content = torch.zeros(batch_size, max_len, dim, dtype=torch.float32)
    labels = torch.zeros(batch_size, max_len, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    for index, row in enumerate(batch):
        length = int(row["length"])
        content[index, :length] = row["content_seq"]
        labels[index, int(row["mistake_step"])] = 1.0
        mask[index, :length] = True
    return {"content_seq": content, "mistake_labels": labels, "mask": mask}
