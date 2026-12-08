from pathlib import Path

import torch
from torch.utils.data import Dataset


def domain_from_name(name):
    low = str(name).lower()
    if "coding" in low:
        return "Coding"
    if "math" in low:
        return "Math"
    return "Agentic"


def load_split(path):
    rows = []
    for file in sorted(Path(path).glob("*.pt")):
        row = torch.load(file, map_location="cpu", weights_only=False)
        row["domain"] = domain_from_name(file.name)
        rows.append(row)
    if not rows:
        raise RuntimeError(f"No .pt samples found in {path}")
    return rows


class CacheDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(batch):
    batch_size = len(batch)
    max_len = max(row["content_features"].shape[0] for row in batch)
    dim = batch[0]["content_features"].shape[1]
    content = torch.zeros(batch_size, max_len, dim, dtype=torch.float32)
    labels = torch.zeros(batch_size, max_len, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.float32)
    for i, row in enumerate(batch):
        length = row["content_features"].shape[0]
        content[i, :length] = torch.as_tensor(row["content_features"], dtype=torch.float32)
        labels[i, :length] = torch.as_tensor(row["mistake_labels"], dtype=torch.float32)
        mask[i, :length] = 1.0
    return {"content_seq": content, "mistake_labels": labels, "mask": mask}


def f1_score(precision, recall):
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
