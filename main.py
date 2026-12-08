"""FABLoc CLI and task defaults."""

from __future__ import annotations

import argparse
import importlib
import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "aftraj": ("aftraj", "aftraj"),
    "algorithm": ("whowhen", "whowhen_algorithm"),
    "handcrafted": ("whowhen", "whowhen_handcrafted"),
}

COMMON_CONFIG = {
    "model": {
        "content_dim": 128,
        "hidden_dim": 64,
        "latent_dim": 64,
        "dropout": 0.5,
        "prefix_initial_logit": 0.0,
        "localization_projection_dim": 64,
        "rho": 0.1,
    },
    "training": {
        "max_joint_epochs": 50,
        "normal_warmup_epochs": 5,
        "joint_warmup_epochs": 10,
        "patience": 10,
        "batch_size": 16,
        "lr": 0.001,
        "weight_decay": 1e-5,
        "gradient_clip": 1.0,
        "lambda_norm": 0.1,
        "gamma": 0.3,
        "lambda_localize": 0.1,
    },
    "evaluation": {
        "threshold": 0.85,
    },
}

TASK_OVERRIDES = {
    "aftraj": {
        "data": {
            "default_train_dir": "data/aftraj/train",
            "default_test_dir": "data/aftraj/test",
        },
        "training": {"min_delta": 0.0001},
    },
    "algorithm": {
        "data": {
            "pool_manifest": "data/whowhen/manifests/algorithm_manifest.jsonl",
            "split_manifest": "data/whowhen/splits.json",
            "pool_filter": {"source_type": "Algorithm-Generated", "split": "test"},
            "expected_counts": {"pool": 126, "train": 25, "test": 101},
        },
        "model": {"dropout": 0.3},
        "evaluation": {"threshold": 0.5},
        "training": {
            "max_joint_epochs": 100,
            "normal_warmup_epochs": 2,
            "patience": 20,
            "batch_size": 8,
            "gamma": 0.5,
            "lambda_localize": 0.2,
        },
    },
    "handcrafted": {
        "data": {
            "pool_manifest": "data/whowhen/manifests/handcrafted_manifest.jsonl",
            "split_manifest": "data/whowhen/splits.json",
            "pool_filter": {"source_type": "Hand-Crafted", "split": "test"},
            "expected_counts": {"pool": 58, "train": 11, "test": 47},
        },
        "model": {"dropout": 0.7, "rho": 0.05},
        "evaluation": {"threshold": 0.5},
        "training": {
            "max_joint_epochs": 150,
            "joint_warmup_epochs": 5,
            "patience": 100,
            "batch_size": 1,
            "weight_decay": 0.001,
            "gradient_clip": 0.5,
            "lambda_norm": 0.03,
            "gamma": 0.8,
        },
    },
}


HYPERPARAMETER_ARGUMENTS = {
    "lambda_norm": ("training", {"type": float, "help": "Normal-state prediction loss weight"}),
    "lambda_localize": ("training", {"type": float, "help": "Backward localization loss weight"}),
    "gamma": ("training", {"type": float, "help": "Penalty for delayed first alarms"}),
    "rho": ("model", {"type": float, "help": "Backward evidence matching temperature"}),
    "normal_warmup_epochs": ("training", {"type": int, "help": "Number of normal warmup epochs"}),
    "joint_warmup_epochs": ("training", {"type": int, "help": "Number of joint warmup epochs"}),
    "threshold": ("evaluation", {"type": float, "help": "Alarm probability threshold"}),
}


def load_config(task, *, cli_args=None):
    overrides = TASK_OVERRIDES[task]
    config = deepcopy({
        **COMMON_CONFIG,
        **overrides,
        "model": COMMON_CONFIG["model"] | overrides.get("model", {}),
        "training": COMMON_CONFIG["training"] | overrides.get("training", {}),
        "evaluation": COMMON_CONFIG["evaluation"] | overrides.get("evaluation", {}),
    })

    for name, (section, _) in HYPERPARAMETER_ARGUMENTS.items():
        value = getattr(cli_args, name, None)
        if value is not None:
            config[section][name] = value
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and test FABLoc.", allow_abbrev=False)
    parser.add_argument("--task", choices=TASKS, default="aftraj")
    parser.add_argument("--seed", type=int, default=42)
    for name, (_, options) in HYPERPARAMETER_ARGUMENTS.items():
        parser.add_argument(f"--{name}", **options)
    args = parser.parse_args(argv)

    from feature_construction import prepare_features

    cfg = load_config(args.task, cli_args=args)
    prepare_features(args.task, cfg)
    module_name, output_name = TASKS[args.task]
    trainer = importlib.import_module(f"tasks.{module_name}.train")
    output_root = ROOT / "outputs" / output_name
    summary = trainer.run(args.seed, cfg, output_root)
    result = {
        "best_epoch": summary["best_epoch"],
        **{name: summary[name] for name in trainer.REPORT_METRICS},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
