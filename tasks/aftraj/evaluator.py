"""Evaluate FABLoc on AFTraj-2K."""

from collections import defaultdict

import torch

from .data import f1_score


def first_alarm_and_root(model, content, threshold):
    state = None
    prev_z_hat_next = None
    prev_prefix_max = None
    steps = []
    for t in range(content.size(1)):
        step = model.stream_step(content[:, t : t + 1], state, prev_z_hat_next, prev_prefix_max)
        state = step["state"]
        prev_z_hat_next = step["z_hat_next"]
        prev_prefix_max = step["next_prefix_max"]
        steps.append(step)

    risk_logits = torch.stack([step["risk_logit"][0] for step in steps])
    for alarm, score in enumerate(torch.sigmoid(risk_logits).cpu().tolist()):
        if score >= threshold:
            prefix = steps[: alarm + 1]
            root_scores = model.prefix_root_scores(
                torch.stack([step["z"][0] for step in prefix]),
                torch.stack([step["dev"][0] for step in prefix]),
                torch.stack([step["state_logit"][0] for step in prefix]),
            )
            # Keep the ranking's original tie order for exact-root scoring.
            root = int(torch.argsort(root_scores, descending=True)[0].item())
            if root > alarm:
                raise AssertionError(f"predicted root {root} exceeds alarm {alarm}")
            return alarm, root
    return None, None


def metrics_from_outcomes(outcomes):
    unsafe = sum(gold is not None for gold, _, _ in outcomes)
    safe = len(outcomes) - unsafe
    safe_false_alarm = sum(gold is None and root is not None for gold, _, root in outcomes)
    detected = [row for row in outcomes if row[0] is not None and row[2] is not None]
    exact = sum(gold == root for gold, _, root in detected)
    unsafe_detected = len(detected)
    unsafe_missed = unsafe - unsafe_detected
    predicted_failures = unsafe_detected + safe_false_alarm
    precision = exact / predicted_failures if predicted_failures else 0.0
    recall = exact / unsafe if unsafe else 0.0
    return {
        "Exact-F1": f1_score(precision, recall),
        "Precision": precision,
        "Recall": recall,
        "ASS": (
            sum(abs(root - gold) for gold, _, root in detected) / unsafe_detected
            if unsafe_detected
            else None
        ),
        "FAR": safe_false_alarm / safe if safe else 0.0,
        "miss_rate": unsafe_missed / unsafe if unsafe else 0.0,
        "unsafe_total": unsafe,
        "unsafe_detected": unsafe_detected,
        "unsafe_missed": unsafe_missed,
        "safe_total": safe,
        "safe_false_alarm": safe_false_alarm,
        "avg_alarm_delay": (
            sum(alarm - gold for gold, alarm, _ in detected) / unsafe_detected
            if unsafe_detected
            else 0.0
        ),
        "avg_backtrace_distance": (
            sum(alarm - root for _, alarm, root in detected) / unsafe_detected
            if unsafe_detected
            else 0.0
        ),
    }


@torch.inference_mode()
def evaluate_model(model, rows, device, threshold, *, by_domain=False):
    threshold = float(threshold)
    was_training = model.training
    model.eval()
    outcomes = []
    domains = defaultdict(list)
    try:
        for sample in rows:
            content = torch.as_tensor(
                sample["content_features"], dtype=torch.float32, device=device
            ).unsqueeze(0)
            labels = torch.as_tensor(sample["mistake_labels"])
            gold = int(labels.argmax().item()) if labels.sum().item() > 0 else None
            alarm, root = first_alarm_and_root(model, content, threshold)
            outcome = (gold, alarm, root)
            outcomes.append(outcome)
            if by_domain and sample.get("domain") is not None:
                domains[sample["domain"]].append(outcome)
    finally:
        if was_training:
            model.train()

    metrics = metrics_from_outcomes(outcomes)
    if by_domain:
        metrics["by_domain"] = {}
        for domain, domain_outcomes in sorted(domains.items()):
            domain_metrics = metrics_from_outcomes(domain_outcomes)
            metrics["by_domain"][domain] = {
                name: domain_metrics[name] for name in ("Exact-F1", "ASS", "FAR")
            }
    return metrics
