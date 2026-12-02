"""Improved Two-Stage TACS training engine (B1-B5).

Implements:
- B1: Live candidate gradients for sampled contexts + periodic bank refresh.
- B2: Cosine similarity selector with learnable logit scale + entropy regularization.
- B3: RLOO (Leave-One-Out) multi-context advantage per query.
- B4: Linear policy-weight warmup + cosine temperature annealing.
- B5: Auxiliary query-only supervision + optional label smoothing.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..metrics import PeakMemoryMonitor
from ..model import TACSModel
from ..train import (
    _autocast_context,
    _candidate_bank_for_loader,
    _encode_full_candidate_bank,
    _load_selected_context,
    unpack_batch,
)


def scheduled_policy_weight(
    epoch: int,
    target_weight: float,
    warmup_epochs: int,
) -> float:
    """Linearly ramp policy_weight from 0 to target_weight after warmup_epochs."""
    if target_weight <= 0.0:
        return 0.0
    if warmup_epochs <= 0:
        return target_weight
    if epoch <= warmup_epochs:
        return 0.0
    # Ramp over warmup_epochs (e.g. if warmup=10, epoch 11..20 ramps 0.1..1.0)
    progress = min(1.0, (epoch - warmup_epochs) / max(1, warmup_epochs))
    return target_weight * progress


def scheduled_temperature(
    epoch: int,
    total_epochs: int,
    tau_start: float,
    tau_end: float,
) -> float:
    """Cosine anneal Gumbel-Softmax temperature from tau_start down to tau_end."""
    if total_epochs <= 1 or tau_start <= tau_end:
        return tau_end
    progress = min(1.0, max(0.0, (epoch - 1) / (total_epochs - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return tau_end + (tau_start - tau_end) * cosine


def _sample_distinct_indices(
    scores: Tensor,
    tau: float,
    num_samples: int,
) -> Tensor:
    """Sample num_samples distinct local candidate indices per query.

    Index 0 comes from Gumbel-Max at temperature tau; remaining indices are
    sampled without replacement from softmax(scores) excluding index 0.
    """
    batch_size, count = scores.shape
    m = min(num_samples, count)
    gumbel_weights = F.gumbel_softmax(scores.detach(), tau=tau, hard=True, dim=-1)
    first_idx = gumbel_weights.argmax(dim=-1, keepdim=True)  # [B, 1]
    if m <= 1:
        return first_idx

    probs = F.softmax(scores.detach().float(), dim=-1)
    probs = probs.scatter(1, first_idx, 0.0)
    row_sums = probs.sum(dim=-1, keepdim=True)
    # Fallback to uniform over remaining entries if probabilities underflowed
    fallback = torch.ones_like(probs).scatter(1, first_idx, 0.0)
    probs = torch.where(row_sums > 1e-8, probs, fallback)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    extra_idx = torch.multinomial(probs, num_samples=m - 1, replacement=False)
    return torch.cat([first_idx, extra_idx], dim=-1)  # [B, M]


def _train_improved_epoch_impl(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    scaler: torch.amp.GradScaler | None = None,
    amp_enabled: bool = False,
    gradient_accumulation_steps: int = 1,
    policy_weight: float = 1.0,
    aux_query_weight: float = 0.5,
    entropy_weight: float = 0.01,
    label_smoothing: float = 0.1,
    rloo_samples: int = 2,
    live_candidate_grad: bool = True,
    bank_refresh_steps: int = 32,
    eps: float = 1e-6,
) -> dict[str, float]:
    if not isinstance(model, TACSModel):
        raise TypeError("Improved training requires TACSModel")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if rloo_samples < 2:
        raise ValueError("rloo_samples must be at least 2 for leave-one-out advantage")

    def _build_bank() -> Tensor:
        bank = _candidate_bank_for_loader(model, loader, device, amp_enabled=amp_enabled)
        if bank is None and hasattr(loader.dataset, "candidate_dataset"):
            bank = _encode_full_candidate_bank(
                model,
                loader.dataset.candidate_dataset,
                device,
                batch_size=loader.batch_size or 1,
                amp_enabled=amp_enabled,
            )
        if bank is None:
            raise ValueError("Improved Two-Stage training requires a candidate_dataset bank")
        return bank

    model.train()
    selection_started_at = time.perf_counter()
    candidate_bank = _build_bank()
    runtime_selection_time = time.perf_counter() - selection_started_at

    loop_started_at = time.perf_counter()
    num_batches = len(loader)
    final_window_size = num_batches % gradient_accumulation_steps
    optimizer_steps = 0
    total_loss = 0.0
    total_task_loss = 0.0
    total_policy_loss = 0.0
    total_entropy = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)
    candidate_dataset = loader.dataset.candidate_dataset
    tau = float(model.selector.temperature)

    for batch_index, batch in enumerate(loader, start=1):
        if (
            bank_refresh_steps > 0
            and batch_index > 1
            and (batch_index - 1) % bank_refresh_steps == 0
        ):
            refresh_t0 = time.perf_counter()
            candidate_bank = _build_bank()
            runtime_selection_time += time.perf_counter() - refresh_t0

        query, target, _ = unpack_batch(batch)
        query = query.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        batch_size = query.size(0)

        has_positions = isinstance(batch, dict) and "candidate_positions" in batch
        if has_positions:
            cand_positions = batch["candidate_positions"].to(device, non_blocking=True)  # [B, K]
            cand_embs = candidate_bank[cand_positions]  # [B, K, D]
        else:
            cand_embs = candidate_bank.unsqueeze(0).expand(batch_size, -1, -1)  # [B, N, D]
            cand_positions = None

        with _autocast_context(device, amp_enabled):
            query_emb = model.selector.encoder(query)  # [B, D]
            raw_scores = model.selector._compute_scores(query_emb, cand_embs)  # [B, K]

            sampled_local = _sample_distinct_indices(raw_scores, tau=tau, num_samples=rloo_samples)  # [B, M]
            m = sampled_local.shape[1]

            if cand_positions is not None:
                sampled_pool_pos = cand_positions.gather(1, sampled_local)  # [B, M]
            else:
                sampled_pool_pos = sampled_local

            # Load sampled context images [B, M, C, H, W]
            flat_ctx = _load_selected_context(
                candidate_dataset,
                sampled_pool_pos.reshape(-1),
                device,
            )
            ctx_images = flat_ctx.reshape(batch_size, m, *query.shape[1:])

            # B1: Live candidate gradients on the M sampled candidates
            if live_candidate_grad:
                live_embs = model.selector.encoder(flat_ctx).reshape(batch_size, m, -1)
                updated_cand_embs = cand_embs.clone().to(live_embs.dtype)
                scatter_idx = sampled_local.unsqueeze(-1).expand(-1, -1, live_embs.shape[-1])
                updated_cand_embs = updated_cand_embs.scatter(1, scatter_idx, live_embs)
                scores = model.selector._compute_scores(query_emb, updated_cand_embs)
            else:
                updated_cand_embs = cand_embs
                scores = raw_scores

            # Differentiable straight-through weights for primary sample m=0
            soft_w = F.softmax(scores / tau, dim=-1)
            hard_w = F.one_hot(sampled_local[:, 0], num_classes=scores.shape[-1]).to(soft_w.dtype)
            st_weights = hard_w - soft_w.detach() + soft_w
            selected_emb_0 = torch.einsum("bn,bnd->bd", st_weights, updated_cand_embs)
            context_proxy = selected_emb_0 - selected_emb_0.detach()

            # Primary paired pass (with grad) + no-context pass (with grad for aux anchor)
            context_logits_0 = model.task_network(query, ctx_images[:, 0], context_proxy=context_proxy)
            no_context_logits = model.task_network(query)

            loss_ctx_0 = F.cross_entropy(
                context_logits_0, target, reduction="none", label_smoothing=label_smoothing
            )
            loss_no_ctx = F.cross_entropy(
                no_context_logits, target, reduction="none", label_smoothing=label_smoothing
            )

            # Extra RLOO samples m=1..M-1 (no_grad: only for reward comparison)
            ce_no_ctx_raw = F.cross_entropy(no_context_logits.detach(), target, reduction="none")
            rewards_list = [(ce_no_ctx_raw - F.cross_entropy(context_logits_0.detach(), target, reduction="none"))]
            with torch.no_grad():
                for sample_idx in range(1, m):
                    extra_logits = model.task_network(query, ctx_images[:, sample_idx])
                    extra_ce = F.cross_entropy(extra_logits, target, reduction="none")
                    rewards_list.append(ce_no_ctx_raw - extra_ce)

            # B3: Leave-One-Out advantage per query
            rewards = torch.stack(rewards_list, dim=-1).detach()  # [B, M]
            baseline = (rewards.sum(dim=-1, keepdim=True) - rewards) / max(1, m - 1)
            advantage = rewards - baseline  # [B, M], zero-mean per query
            adv_std = advantage.std(unbiased=False)
            if float(adv_std.item()) > eps:
                advantage = advantage / (adv_std + eps)

            log_probs = F.log_softmax(scores.float(), dim=-1)
            chosen_log_probs = log_probs.gather(1, sampled_local)  # [B, M]
            policy_loss = -(chosen_log_probs * advantage.float()).mean()

            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            if entropy_weight > 0.0:
                policy_loss = policy_loss - entropy_weight * entropy

            task_loss = loss_ctx_0.mean()
            loss = task_loss + policy_weight * policy_loss
            if aux_query_weight > 0.0:
                loss = loss + aux_query_weight * loss_no_ctx.mean()

        window_size = gradient_accumulation_steps
        if final_window_size and batch_index > num_batches - final_window_size:
            window_size = final_window_size
        backward_loss = loss / window_size
        if scaler is not None and scaler.is_enabled():
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()

        should_step = (
            batch_index % gradient_accumulation_steps == 0
            or batch_index == num_batches
        )
        if should_step:
            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

        total_loss += float(loss.item()) * batch_size
        total_task_loss += float(task_loss.item()) * batch_size
        total_policy_loss += float(policy_loss.item()) * batch_size
        total_entropy += float(entropy.item()) * batch_size
        preds = context_logits_0.argmax(dim=-1)
        correct += int((preds == target).sum().item())
        total += batch_size

    model_time = time.perf_counter() - loop_started_at
    end_to_end_time = model_time + runtime_selection_time
    return {
        "loss": round(total_loss / max(1, total), 4),
        "task_loss": round(total_task_loss / max(1, total), 4),
        "policy_loss": round(total_policy_loss / max(1, total), 4),
        "policy_entropy": round(total_entropy / max(1, total), 4),
        "accuracy": round(correct / max(1, total), 4),
        "throughput": round(total / max(1e-5, end_to_end_time), 2),
        "time": round(end_to_end_time, 2),
        "end_to_end_time_s": round(end_to_end_time, 4),
        "model_time_s": round(model_time, 4),
        "selection_precompute_time_s": round(runtime_selection_time, 4),
        "latency_ms_per_query": round(end_to_end_time * 1000 / max(1, total), 4),
        "optimizer_steps": optimizer_steps,
    }


def train_improved_epoch(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, float | None]:
    """Train one improved Two-Stage epoch with peak memory tracking."""
    with PeakMemoryMonitor(device) as memory_monitor:
        result = _train_improved_epoch_impl(model, loader, optimizer, device, **kwargs)
    return {**result, **memory_monitor.result().as_dict()}
