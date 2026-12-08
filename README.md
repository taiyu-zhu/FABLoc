# FABLoc: Forward Alarm Triggering and Backward Error Localization for Online Auditing of Multi-Agent Systems

## Overview

FABLoc is a lightweight two-stage framework that decomposes online auditing of multi-agent systems (MAS) into forward alarm triggering and backward error localization. It monitors deviations from normal execution to decide when to raise an alarm, then uses evidence from the observed prefix to identify the decisive error.

## Requirements

Python 3.10–3.12 is required. To install requirements:

```bash
pip install -r requirements.txt
```

## Data Preparation

- **AFTraj-2K.** Download `aftraj_safe.parquet`, `aftraj_unsafe.parquet`, and `splits_test.json` from [AgentForesight](https://huggingface.co/datasets/ZBox008003/AFTraj/tree/11191169d3d99298df098eee8d83db425117faba).
- **Who&When.** Download both `Algorithm-Generated/` and `Hand-Crafted/` from [Who&When](https://github.com/ag2ai/Agents_Failure_Attribution/tree/main/Who%26When). The fixed Who&When train and test sample IDs are listed in [splits.json](data/whowhen/splits.json).

Place the downloaded files under `data/` as shown below.

```text
data/
├── aftraj/
│   ├── aftraj_safe.parquet
│   ├── aftraj_unsafe.parquet
│   └── splits_test.json
└── whowhen/
    ├── Algorithm-Generated/
    ├── Hand-Crafted/
    └── splits.json
```

## Training and Evaluation

Each command reuses cached step features and encodes missing features with Qwen3-Embedding-0.6B, then trains FABLoc and reports metrics on the corresponding test split.

```bash
# AFTraj-2K
python main.py --task aftraj

# Algorithm-Generated
python main.py --task algorithm

# Hand-Crafted
python main.py --task handcrafted
```

The key hyperparameters are listed below.

| Hyperparameter | Description |
| --- | --- |
| `--lambda_norm` | Weight of the normal-state prediction loss ($\lambda_{\mathrm{norm}}$ in the paper). |
| `--lambda_localize` | Weight of the backward localization loss ($\lambda_{\mathrm{localize}}$ in the paper). |
| `--gamma` | Strength of the penalty for delayed first alarms ($\gamma$ in the paper). |
| `--rho` | Temperature for cosine similarity in backward evidence matching ($\rho$ in the paper). |
| `--normal_warmup_epochs` | Epochs spent learning normal transitions before joint training. |
| `--joint_warmup_epochs` | Joint training epochs before localization feedback updates the shared state representation. |
| `--threshold` | Alarm probability threshold for online evaluation ($\theta$ in the paper). |

## LLM-based Baseline

Our LLM baselines follow the online auditing prompt from [AgentForesight](https://github.com/ZBox1005/AgentForesight).

## Citation

```bibtex
@inproceedings{zhu2027fabloc,
  title = {{FABLoc}: Forward Alarm Triggering and Backward Error Localization for Online Auditing of Multi-Agent Systems},
  author = {Taiyu Zhu and Yifan Wu and Weilin Jin and Ying Li},
  booktitle = {Proceedings of the 41st Annual AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
