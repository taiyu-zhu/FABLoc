import math

import torch
import torch.nn.functional as F
from torch import nn


def causal_prefix_max_prev(logits, mask=None, initial_value=0.0):
    """Compute the preceding prefix maximum. Callers control gradient flow."""
    batch, length = logits.shape
    init = torch.full((batch, 1), float(initial_value), device=logits.device, dtype=logits.dtype)
    if length == 1:
        out = init
    else:
        hist = torch.cat([init, logits[:, :-1]], dim=1)
        out = torch.cummax(hist, dim=1).values
    if mask is not None:
        out = out * mask.float()
    return out


class ForwardAlarmTrigger(nn.Module):
    """Predict normal states and trigger alarms."""

    def __init__(
        self, content_dim=128, hidden_dim=64, latent_dim=64, dropout=0.5, prefix_initial_logit=0.0
    ):
        super().__init__()
        self.input_ln = nn.LayerNorm(content_dim)
        self.lstm = nn.LSTM(
            content_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=False,
            batch_first=True,
            dropout=dropout,
        )
        self.output_ln = nn.LayerNorm(hidden_dim)
        self.to_z = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.normal_next = nn.Linear(hidden_dim, latent_dim)
        self.dev_weight = nn.Parameter(torch.zeros(latent_dim))
        self.dev_bias = nn.Parameter(torch.zeros(()))
        self.prefix_initial_logit = float(prefix_initial_logit)

    def state_logits_from_dev(self, dev):
        return torch.einsum("btd,d->bt", dev, self.dev_weight) + self.dev_bias

    def prefix_margin_logits_from_state(self, state_logits, mask=None):
        prefix_max_prev = causal_prefix_max_prev(
            state_logits.detach(), mask=mask, initial_value=self.prefix_initial_logit
        )
        risk_logits = state_logits - prefix_max_prev
        if mask is not None:
            risk_logits = risk_logits * mask.float()
        return risk_logits

    def forward(self, content_seq, mask):
        _batch, length, _ = content_seq.shape
        mask_f = mask.unsqueeze(-1).float()
        x = self.input_ln(content_seq) * mask_f
        lengths = mask.sum(1).cpu().long().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=length)
        hidden = self.output_ln(out) * mask_f
        z = F.normalize(self.to_z(hidden), dim=-1) * mask_f
        z_hat_next = F.normalize(self.normal_next(hidden), dim=-1) * mask_f
        z_hat_current = torch.cat([torch.zeros_like(z[:, :1]), z_hat_next[:, :-1]], dim=1)
        dev = z - z_hat_current.detach()
        dev[:, 0] = 0.0
        dev = dev * mask_f
        state_logits = self.state_logits_from_dev(dev) * mask.float()
        risk_logits = self.prefix_margin_logits_from_state(state_logits, mask=mask)
        return {
            "z": z,
            "z_hat_next": z_hat_next,
            "dev": dev,
            "state_logits": state_logits,
            "risk_logits": risk_logits,
        }

    def stream_step(self, content_t, state, prev_z_hat_next=None, prev_prefix_max=None):
        x_t = self.input_ln(content_t)
        out_t, state = self.lstm(x_t, state)
        h_t = self.output_ln(out_t[:, 0])
        z_t = F.normalize(self.to_z(h_t), dim=-1)
        z_hat_next = F.normalize(self.normal_next(h_t), dim=-1)
        dev_t = torch.zeros_like(z_t) if prev_z_hat_next is None else z_t - prev_z_hat_next.detach()
        state_logit = torch.einsum("bd,d->b", dev_t, self.dev_weight) + self.dev_bias
        if prev_prefix_max is None:
            prefix_max_prev = torch.full_like(state_logit, self.prefix_initial_logit)
        else:
            prefix_max_prev = prev_prefix_max.detach()
        risk_logit = state_logit - prefix_max_prev
        next_prefix_max = torch.maximum(prefix_max_prev, state_logit.detach())
        return {
            "state": state,
            "z_hat_next": z_hat_next,
            "next_prefix_max": next_prefix_max,
            "z": z_t,
            "dev": dev_t,
            "state_logit": state_logit,
            "risk_logit": risk_logit,
        }


class BackwardErrorLocalizer(nn.Module):
    """Match deviations to candidate steps in the visible prefix."""

    def __init__(self, latent_dim=64, projection_dim=64, rho=0.1):
        super().__init__()
        rho = float(rho)
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be finite and positive")
        self.cause_proj = nn.Linear(latent_dim, projection_dim, bias=False)
        self.evidence_proj = nn.Linear(latent_dim, projection_dim, bias=False)
        self.rel_bias = nn.Embedding(257, 1)
        self.rho = rho

    def transport(self, z, dev, candidate_indices, evidence_indices):
        if not candidate_indices or not evidence_indices:
            raise ValueError("candidate_indices and evidence_indices must be non-empty")
        device = z.device
        cidx = torch.as_tensor(candidate_indices, device=device, dtype=torch.long)
        eidx = torch.as_tensor(evidence_indices, device=device, dtype=torch.long)
        keys = F.normalize(self.cause_proj(z[cidx]), dim=-1)
        queries = F.normalize(self.evidence_proj(dev[eidx]), dim=-1)
        logits = queries @ keys.t() / self.rho
        # Larger gaps share the last bias entry.
        dist = (eidx[:, None] - cidx[None, :]).clamp(0, self.rel_bias.num_embeddings - 1)
        logits = logits + self.rel_bias(dist).squeeze(-1)
        valid = cidx[None, :] <= eidx[:, None]
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        transport = torch.softmax(logits, dim=-1)
        return transport, valid

    def scores(self, z, dev, gate_logits, candidate_indices, evidence_indices):
        transport, valid = self.transport(z, dev, candidate_indices, evidence_indices)
        eidx = torch.as_tensor(evidence_indices, device=z.device, dtype=torch.long)
        gate = torch.sigmoid(gate_logits[eidx])
        return (gate[:, None] * transport * valid.float()).sum(dim=0)

    def matching_loss(self, z, dev, t, gold):
        candidate_indices = list(range(t + 1))
        evidence_indices = list(range(gold, t + 1))
        transport, _valid = self.transport(z, dev, candidate_indices, evidence_indices)
        target = torch.full((len(evidence_indices),), gold, device=z.device, dtype=torch.long)
        return F.nll_loss(torch.log(transport.clamp_min(1e-12)), target)


class FABLoc(nn.Module):
    """Coupled forward alarm triggering and backward error localization."""

    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        self.stage1 = ForwardAlarmTrigger(
            m["content_dim"],
            m["hidden_dim"],
            m["latent_dim"],
            m["dropout"],
            prefix_initial_logit=m.get("prefix_initial_logit", 0.0),
        )
        self.localizer = BackwardErrorLocalizer(
            latent_dim=m["latent_dim"],
            projection_dim=m["localization_projection_dim"],
            rho=m["rho"],
        )

    def forward(self, content_seq, mask):
        return self.stage1(content_seq, mask)

    def stream_step(self, content_t, state, prev_z_hat_next=None, prev_prefix_max=None):
        return self.stage1.stream_step(content_t, state, prev_z_hat_next, prev_prefix_max)

    def prefix_root_scores(self, z_prefix, dev_prefix, gate_logits_prefix):
        indices = list(range(z_prefix.size(0)))
        return self.localizer.scores(
            z_prefix, dev_prefix, gate_logits_prefix, indices, indices
        )


def normal_transition_mask(labels, mask):
    active = torch.zeros_like(mask, dtype=torch.bool)
    unsafe = labels.sum(1) > 0
    gold = labels.argmax(1)
    lengths = mask.sum(1).long()
    for i in range(labels.size(0)):
        length = int(lengths[i])
        for t in range(max(length - 1, 0)):
            target_index = t + 1
            if unsafe[i] and target_index >= int(gold[i]):
                continue
            active[i, t] = True
    return active & mask.bool()


def normal_prediction_loss(outputs, labels, mask):
    active = normal_transition_mask(labels, mask)[:, :-1]
    if not active.any():
        return outputs["z"].sum() * 0.0
    pred = outputs["z_hat_next"][:, :-1]
    target = outputs["z"][:, 1:].detach()
    return (1.0 - F.cosine_similarity(pred[active], target[active], dim=-1)).mean()


def trigger_loss(outputs, labels, mask, gamma):
    logits = outputs["risk_logits"]
    valid = mask.bool()
    log_no_alarm = F.logsigmoid(-logits)
    log_alarm = F.logsigmoid(logits)
    unsafe = labels.sum(dim=1) > 0
    gold = labels.argmax(dim=1)
    batch_size, length = labels.shape
    time_idx = torch.arange(length, device=labels.device).unsqueeze(0).expand(batch_size, -1)
    losses = []
    for i in range(batch_size):
        valid_i = valid[i]
        if not bool(valid_i.any()):
            continue
        if not bool(unsafe[i]):
            losses.append(-log_no_alarm[i][valid_i].sum())
            continue
        k = int(gold[i].item())
        pre_mask = valid_i & (time_idx[i] < k)
        post_mask = valid_i & (time_idx[i] >= k)
        pre_loss = -log_no_alarm[i][pre_mask].sum()
        post_log_no = log_no_alarm[i][post_mask]
        post_log_alarm = log_alarm[i][post_mask]
        prefix_log_no_before = torch.cumsum(post_log_no, dim=0) - post_log_no
        log_first_alarm = prefix_log_no_before + post_log_alarm
        distances = torch.arange(post_log_alarm.numel(), device=logits.device, dtype=logits.dtype)
        weighted_log_prob = torch.logsumexp(-float(gamma) * distances + log_first_alarm, dim=0)
        losses.append(pre_loss - weighted_log_prob)
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def route_name(cfg, joint_epoch):
    return (
        "localization_input_detach"
        if joint_epoch <= cfg["training"]["joint_warmup_epochs"]
        else "dev_detach_state_gate"
    )


def routed_localization_inputs(outputs, cfg, joint_epoch):
    route = route_name(cfg, joint_epoch)
    z = outputs["z"]
    dev = outputs["dev"].detach()
    if route == "localization_input_detach":
        z = z.detach()
    return z, dev, route


def localization_loss(model, outputs, labels, mask, cfg, joint_epoch):
    losses = []
    lengths = mask.sum(dim=1).long()
    unsafe = labels.sum(dim=1) > 0
    gold = labels.argmax(dim=1)
    z_all, dev_all, route = routed_localization_inputs(outputs, cfg, joint_epoch)
    for b in range(labels.size(0)):
        if not bool(unsafe[b]):
            continue
        k_star = int(gold[b].item())
        length = int(lengths[b].item())
        for t in range(k_star, length):
            losses.append(model.localizer.matching_loss(z_all[b], dev_all[b], t=t, gold=k_star))
    loss = torch.stack(losses).mean() if losses else outputs["risk_logits"].sum() * 0.0
    return loss, route
