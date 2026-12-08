"""Evaluate Who&When using the first alarm and its visible prefix."""

from __future__ import annotations

import torch


def evaluate_samples(model, samples, device, threshold):
    """Batch causal scoring and aggregate localization metrics at one threshold."""
    was_training = model.training
    model.eval()
    total = len(samples)
    detected = step_correct = agent_correct = alarm_step_correct = absolute_error = 0
    try:
        with torch.inference_mode():
            if samples:
                max_length = max(sample.length for sample in samples)
                dim = samples[0].content_features.shape[-1]
                content = torch.zeros((total, max_length, dim), device=device)
                mask = torch.zeros((total, max_length), dtype=torch.bool, device=device)
                for index, sample in enumerate(samples):
                    content[index, : sample.length] = sample.content_features.to(device)
                    mask[index, : sample.length] = True

                outputs = model(content, mask)
                for index, sample in enumerate(samples):
                    risk_scores = torch.sigmoid(outputs["risk_logits"][index, : sample.length])
                    crossing = torch.nonzero(risk_scores >= threshold, as_tuple=False)
                    if not crossing.numel():
                        continue
                    alarm_t = int(crossing[0, 0].item())
                    z = outputs["z"][index, : alarm_t + 1]
                    dev = outputs["dev"][index, : alarm_t + 1]
                    state_logits = outputs["state_logits"][index, : alarm_t + 1]
                    root_scores = model.prefix_root_scores(z, dev, state_logits)
                    predicted_step = int(torch.argsort(root_scores, descending=True)[0].item())
                    if predicted_step > alarm_t:
                        raise AssertionError(
                            f"Future root predicted for {sample.sample_id}: {predicted_step}>{alarm_t}"
                        )

                    predicted_agent = int(sample.step_agent_ids[predicted_step])
                    detected += 1
                    step_correct += predicted_step == sample.mistake_step
                    agent_correct += predicted_agent == sample.mistake_agent
                    alarm_step_correct += alarm_t == sample.mistake_step
                    absolute_error += abs(predicted_step - sample.mistake_step)
    finally:
        if was_training:
            model.train()

    return {
        "n": total,
        "Step-Acc": step_correct / total if total else 0.0,
        "Agent-Acc": agent_correct / total if total else 0.0,
        "ASS": absolute_error / detected if detected else None,
        "detected_count": detected,
        "localization_net_gain": step_correct - alarm_step_correct,
    }
