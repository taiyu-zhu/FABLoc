"""Build and cache frozen step features."""

import json
import os
import re
import sys
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parent
WHOWHEN_SUBSETS = {
    "algorithm": "Algorithm-Generated",
    "handcrafted": "Hand-Crafted",
}


def _package_path(path):
    return PACKAGE_ROOT / Path(path)


def _valid_trajectory_id(value):
    return isinstance(value, str) and bool(value) and Path(value).name == value and value not in {".", ".."}


def _aftraj_step_text(turn):
    action = _to_text(turn.get("action"))
    return f"[ACTION] {action}" if action.strip() else _to_text(turn.get("content"))


def _to_text(value):
    if value is None:
        return ""
    if isinstance(value, (np.ndarray, list, tuple)) and len(value) == 0:
        return ""
    return str(value)


def _read_test_ids(path):
    split = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(split, dict):
        raise ValueError(f"{path} must contain an object with safe and unsafe test lists")
    tests = {}
    for key in ("test_safe", "test_unsafe"):
        ids = split.get(key)
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise ValueError(f"{path} must contain a list of trajectory IDs at {key}")
        tests[key] = set(ids)
        if len(tests[key]) != len(ids):
            raise ValueError(f"{path} contains duplicate IDs at {key}")
    if tests["test_safe"] & tests["test_unsafe"]:
        raise ValueError(f"{path} assigns an ID to both safe and unsafe trajectories")
    return tests


def _aftraj_inputs(safe_parquet, unsafe_parquet, split_file, split_dirs):
    import pandas as pd

    tests = _read_test_ids(split_file)
    inputs = []
    seen = set()
    for path, is_safe, test_key in (
        (safe_parquet, True, "test_safe"),
        (unsafe_parquet, False, "test_unsafe"),
    ):
        columns = ["conv_id", "turns"]
        if not is_safe:
            columns.append("mistake_step")
        rows = pd.read_parquet(path, columns=columns)
        ids = list(rows["conv_id"])
        if not all(_valid_trajectory_id(value) for value in ids):
            raise ValueError(f"{path} has an invalid trajectory ID")
        id_set = set(ids)
        if len(id_set) != len(ids) or seen & id_set:
            raise ValueError(f"{path} has duplicate trajectory IDs")
        seen.update(id_set)
        missing = tests[test_key] - id_set
        if missing:
            raise ValueError(f"{path} is missing {len(missing)} official test trajectories")

        for row in rows.itertuples(index=False):
            split = "test" if row.conv_id in tests[test_key] else "train"
            inputs.append((split, row, is_safe))

    for split, directory in split_dirs.items():
        expected_paths = {
            directory / f"{row.conv_id}_features.pt"
            for row_split, row, _ in inputs if row_split == split
        }
        if not expected_paths:
            raise ValueError(f"AFTraj {split} split has no trajectories")
        if set(directory.glob("*.pt")) - expected_paths:
            raise ValueError(f"{directory} has feature files outside the supplied split")
    return inputs


def _encode_texts(texts, encoder):
    import torch

    from Q3Emb import CONTENT_DIM

    vectors = [
        encoder.encode(text) if text.strip() else torch.zeros(CONTENT_DIM, dtype=torch.float32)
        for text in texts
    ]
    features = torch.stack(vectors)
    if not _valid_feature_tensor(features, len(texts)):
        raise ValueError("The encoder returned invalid content features")
    return features


def _aftraj_mistake_step(row, is_safe):
    turns = row.turns
    if turns is None or len(turns) == 0:
        raise ValueError(f"Trajectory {row.conv_id} has no turns")
    if is_safe:
        return None
    root = row.mistake_step
    if isinstance(root, (np.ndarray, list, tuple)):
        root = root[0] if len(root) else None
    try:
        root = int(root)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Trajectory {row.conv_id} has an invalid mistake_step") from error
    if not 0 <= root < len(turns):
        raise ValueError(f"Trajectory {row.conv_id} has an out-of-range mistake_step")
    return root


def _aftraj_metadata(conv_id, length, mistake_step):
    import torch

    labels = torch.zeros(length, dtype=torch.int64)
    if mistake_step is not None:
        labels[mistake_step] = 1
    return {
        "mistake_labels": labels,
        "is_safe": mistake_step is None,
        "conv_id": conv_id,
    }


def _valid_feature_tensor(features, length):
    import torch

    from Q3Emb import CONTENT_DIM

    return (
        isinstance(features, torch.Tensor)
        and features.shape == (length, CONTENT_DIM)
        and features.dtype == torch.float32
        and features.layout == torch.strided
        and bool(torch.isfinite(features).all())
    )


def _valid_cached_features(path, length, aftraj_label=None):
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, FileNotFoundError, RuntimeError, UnpicklingError, ValueError):
        return False
    if not isinstance(payload, dict) or not _valid_feature_tensor(payload.get("content_features"), length):
        return False
    if aftraj_label is None:
        return True
    conv_id, mistake_step = aftraj_label
    labels = payload.get("mistake_labels")
    return (
        payload.get("conv_id") == conv_id
        and payload.get("is_safe") is (mistake_step is None)
        and isinstance(labels, torch.Tensor)
        and labels.shape == (length,)
        and labels.dtype == torch.int64
        and labels.layout == torch.strided
        and int(torch.count_nonzero(labels)) == int(mistake_step is not None)
        and (mistake_step is None or bool(labels[mistake_step] == 1))
    )


def _encoder_request():
    from Q3Emb import CONTENT_DIM, DEFAULT_MODEL, MAX_LENGTH

    return {
        "format_version": 1,
        "model": DEFAULT_MODEL,
        "content_dim": CONTENT_DIM,
        "max_length": MAX_LENGTH,
    }


def _is_hub_commit(revision):
    return isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) is not None


def _read_cache_metadata(path, feature_dirs, request):
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if any(file for folder in feature_dirs for file in folder.glob("*.pt")):
            raise ValueError(
                f"Feature files in {path.parent} have no encoder metadata. "
                "Move the existing cache before generating features in this location."
            ) from None
        return None
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid encoder metadata in {path}") from error

    encoder = metadata.get("encoder") if isinstance(metadata, dict) else None
    if (
        not isinstance(encoder, dict)
        or encoder.get("dtype") not in ("float16", "float32")
        or encoder != {**request, "dtype": encoder["dtype"]}
    ):
        raise ValueError(
            f"The encoder does not match the cache at {path.parent}. "
            "Move the existing cache before generating features in this location."
        )
    if not _is_hub_commit(metadata.get("revision")):
        raise ValueError(f"Invalid encoder revision in {path}")
    return metadata


def _open_cache_encoder(path, request, metadata):
    import torch

    from Q3Emb import Qwen3Embedding

    cached_dtype = metadata["encoder"]["dtype"] if metadata is not None else None
    device = torch.device("cuda" if cached_dtype != "float32" and torch.cuda.is_available() else "cpu")
    dtype = "float16" if device.type == "cuda" else "float32"
    if cached_dtype is not None and cached_dtype != dtype:
        raise ValueError(
            f"Repairing the cache at {path.parent} requires its original encoder precision "
            f"({cached_dtype}); the selected device would use {dtype}."
        )
    revision = metadata["revision"] if metadata is not None else None
    encoder = Qwen3Embedding(device, revision=revision)
    loaded_revision = encoder.revision
    if not _is_hub_commit(loaded_revision):
        raise ValueError(f"Cannot identify the encoder revision for {request['model']}")
    identity = {"encoder": {**request, "dtype": dtype}, "revision": loaded_revision}
    if metadata is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
            name = temporary.name
            try:
                json.dump(identity, temporary, indent=2)
                temporary.write("\n")
                temporary.close()
                # Keep the first encoder record when writers race.
                try:
                    os.link(name, path)
                except FileExistsError:
                    metadata = _read_cache_metadata(path, (), request)
            finally:
                Path(name).unlink(missing_ok=True)
    if metadata is not None and any(metadata[key] != value for key, value in identity.items()):
        raise ValueError(f"The loaded encoder does not match the cache at {path.parent}")
    return encoder


def _save_features(destination, features):
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        name = temporary.name
        try:
            torch.save(features, temporary)
            temporary.close()
            os.replace(name, destination)
        finally:
            Path(name).unlink(missing_ok=True)


def _aftraj_cache_complete(split_dirs, inventory):
    if not isinstance(inventory, dict) or inventory.keys() != split_dirs.keys():
        return False
    seen = set()
    for split, directory in split_dirs.items():
        rows = inventory[split]
        if not isinstance(rows, dict) or not rows:
            return False
        paths = set()
        for conv_id, entry in rows.items():
            if not _valid_trajectory_id(conv_id) or conv_id in seen:
                return False
            if not isinstance(entry, list) or len(entry) != 2:
                return False
            length, mistake_step = entry
            if type(length) is not int or length < 1:
                return False
            if mistake_step is not None and (type(mistake_step) is not int or not 0 <= mistake_step < length):
                return False
            path = directory / f"{conv_id}_features.pt"
            if not _valid_cached_features(path, length, (conv_id, mistake_step)):
                return False
            paths.add(path)
            seen.add(conv_id)
        if paths != set(directory.glob("*.pt")):
            return False
    return True


def _prepare_aftraj(data, request):
    from tqdm import tqdm

    split_dirs = {split: _package_path(data[f"default_{split}_dir"]) for split in ("train", "test")}
    if split_dirs["train"].resolve() == split_dirs["test"].resolve():
        raise ValueError("AFTraj train and test feature directories must differ")
    data_dir = split_dirs["train"].parent
    cache_path = data_dir / "encoder.json"
    cache_metadata = _read_cache_metadata(cache_path, split_dirs.values(), request)
    if cache_metadata is not None and _aftraj_cache_complete(split_dirs, cache_metadata.get("trajectories")):
        return

    inputs = _aftraj_inputs(
        data_dir / "aftraj_safe.parquet",
        data_dir / "aftraj_unsafe.parquet",
        data_dir / "splits_test.json",
        split_dirs,
    )
    inventory = {split: {} for split in split_dirs}
    pending = []
    for split, row, is_safe in inputs:
        mistake_step = _aftraj_mistake_step(row, is_safe)
        length = len(row.turns)
        inventory[split][row.conv_id] = [length, mistake_step]
        destination = split_dirs[split] / f"{row.conv_id}_features.pt"
        if not _valid_cached_features(destination, length, (row.conv_id, mistake_step)):
            pending.append((destination, row, mistake_step))
    if pending:
        encoder = _open_cache_encoder(cache_path, request, cache_metadata)
        for destination, row, mistake_step in tqdm(pending, desc="Encoding AFTraj-2K"):
            metadata = _aftraj_metadata(row.conv_id, len(row.turns), mistake_step)
            features = _encode_texts([_aftraj_step_text(turn) for turn in row.turns], encoder)
            _save_features(destination, {**metadata, "content_features": features})
    cache_metadata = _read_cache_metadata(cache_path, split_dirs.values(), request)
    _save_cache_text(cache_path, json.dumps({**cache_metadata, "trajectories": inventory}, indent=2) + "\n")
    print(f"AFTraj-2K cache ready: {len(inventory['train'])} train, {len(inventory['test'])} test", file=sys.stderr)


def _whowhen_agent_name(value):
    name = " ".join((value or "").split()).replace("Websurfer", "WebSurfer")
    return "Orchestrator" if name.startswith("Orchestrator") else name


def _whowhen_step_agent(turn):
    for key in ("name", "role", "agent"):
        name = _whowhen_agent_name(turn.get(key))
        if name:
            return name
    return ""


def _whowhen_inputs(data_dir, subset, sample_ids):
    source_type = WHOWHEN_SUBSETS[subset]
    source_dir = data_dir / source_type
    if (source_dir / "test").is_dir():
        source_dir /= "test"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Who&When input directory is missing: {source_dir}")
    paths = {
        f"{source_type}:test:{path.stem}": path
        for path in sorted(source_dir.glob("*.json"))
    }
    if sample_ids != paths.keys():
        raise ValueError(f"{source_type} test JSON files do not match the released split")

    entries = []
    for sample_id, path in paths.items():
        log = json.loads(path.read_text(encoding="utf-8"))
        history = log["history"]
        mistake_step = int(log["mistake_step"])
        if not 0 <= mistake_step < len(history):
            raise ValueError(f"{path} has an out-of-range mistake_step")
        step_agents = [_whowhen_step_agent(turn) for turn in history]
        agent_ids = {name: index for index, name in enumerate(dict.fromkeys(step_agents))}
        mistake_agent = _whowhen_agent_name(log["mistake_agent"])
        if "" in agent_ids or mistake_agent not in agent_ids:
            raise ValueError(f"{path} has invalid agent metadata")

        destination = data_dir / subset / "features" / f"{path.stem}_multi_features.pt"
        row = {
            "sample_id": sample_id,
            "source_type": source_type,
            "split": "test",
            "length": len(history),
            "mistake_step_json": mistake_step,
            "mistake_agent": agent_ids[mistake_agent],
            "step_agent_ids": [agent_ids[name] for name in step_agents],
            "source_pt_path": (
                destination.relative_to(PACKAGE_ROOT) if destination.is_relative_to(PACKAGE_ROOT) else destination
            ).as_posix(),
        }
        texts = [_to_text(turn.get("content")) for turn in history]
        entries.append((destination, row, texts))
    return entries


def _save_cache_text(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        name = temporary.name
        try:
            temporary.write(contents)
            temporary.close()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def _whowhen_split_ids(split_path, source_type, expected_counts):
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    split = splits.get(source_type, splits)
    train_ids, test_ids = split["train_ids"], split["test_ids"]
    prefix = f"{source_type}:test:"
    sample_ids = train_ids + test_ids
    if (
        len(train_ids) != int(expected_counts["train"])
        or len(test_ids) != int(expected_counts["test"])
        or len(sample_ids) != int(expected_counts["pool"])
        or any(
            not isinstance(value, str) or not value.startswith(prefix)
            or not _valid_trajectory_id(value[len(prefix):])
            for value in sample_ids
        )
        or len(set(sample_ids)) != len(sample_ids)
    ):
        raise ValueError(f"Invalid {source_type} sample IDs in {split_path}")
    return set(sample_ids)


def _whowhen_cache_complete(pool_path, feature_dir, source_type, sample_ids):
    from tasks.whowhen.data import read_jsonl, read_step_labels

    try:
        rows = read_jsonl(pool_path)
    except (FileNotFoundError, ValueError):
        return False
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("source_type") != source_type or row.get("split") != "test":
            return False
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in sample_ids or sample_id in seen:
            return False
        try:
            length, _, _, _ = read_step_labels(row)
        except ValueError:
            return False
        path = row.get("source_pt_path")
        if not isinstance(path, str):
            return False
        expected_path = feature_dir / f"{sample_id.rsplit(':', 1)[1]}_multi_features.pt"
        if _package_path(path) != expected_path or not _valid_cached_features(expected_path, length):
            return False
        seen.add(sample_id)
    return seen == sample_ids


def _prepare_whowhen(task, data, request):
    from tqdm import tqdm

    name = WHOWHEN_SUBSETS[task]
    if data["pool_filter"] != {"source_type": name, "split": "test"}:
        raise ValueError(f"Who&When task {task} requires the {name} upstream test pool")
    split_path = _package_path(data["split_manifest"])
    data_dir = split_path.parent
    pool_path = _package_path(data["pool_manifest"])
    cache_root = data_dir / task
    feature_dir = cache_root / "features"
    cache_path = cache_root / "encoder.json"
    sample_ids = _whowhen_split_ids(split_path, name, data["expected_counts"])
    cache_metadata = _read_cache_metadata(cache_path, (feature_dir,), request)
    if cache_metadata is not None and _whowhen_cache_complete(pool_path, feature_dir, name, sample_ids):
        return

    inputs = _whowhen_inputs(data_dir, task, sample_ids)
    pending = [
        (destination, texts)
        for destination, row, texts in inputs
        if not _valid_cached_features(destination, row["length"])
    ]
    if pending:
        encoder = _open_cache_encoder(cache_path, request, cache_metadata)
        for destination, texts in tqdm(pending, desc=f"Encoding {name}"):
            _save_features(destination, {"content_features": _encode_texts(texts, encoder)})

    _save_cache_text(pool_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for _, row, _ in inputs))
    print(f"{name} cache ready: {len(inputs)} trajectories", file=sys.stderr)


def prepare_features(task, cfg):
    """Prepare the configured benchmark features before training or evaluation."""
    from Q3Emb import CONTENT_DIM

    if cfg["model"]["content_dim"] != CONTENT_DIM:
        raise ValueError(f"The frozen encoder produces {CONTENT_DIM}-dimensional features")
    request = _encoder_request()
    if task == "aftraj":
        _prepare_aftraj(cfg["data"], request)
    elif task in WHOWHEN_SUBSETS:
        _prepare_whowhen(task, cfg["data"], request)
    else:
        raise ValueError(f"Unknown task: {task}")
