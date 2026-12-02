"""Paper-faithful Task-Aligned Context Selection (Guo et al., CVPR 2026).

Faithfully implements Equations (1)-(10) and Section 4.2 without ad-hoc proxy
hacks or heuristic regularizers:
- Full candidate pool scoring: s_c^i = z_q^T z_c^i (Eq. 1), no top-k prefilter.
- Exact Straight-Through Gumbel-Softmax (tau=0.1) in patch-embedding space
  before Transformer blocks (Eq. 4-6 & Sec. 4.2), replacing the cross-space
  zero-value embedding proxy.
- Fresh candidate pool bank + patch-token bank per optimizer step, plus live
  gradient through z_c of the selected candidate.
- Detached query-only reward baseline r = L_ce(q, empty) - L_ce(q, c) (Eq. 8).
- Exact batch-64 advantage standardization via two-pass effective-batch replay
  (Eq. 9 & Sec. 4.2).
- Joint loss L_TACS = L_grad + lambda * L_policy with lambda=1.0, tau=0.1 (Eq. 10).
"""
from __future__ import annotations

from itertools import islice
import time
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..effective_batch import capture_buffers, capture_rng, restore_buffers, restore_rng
from ..metrics import PeakMemoryMonitor
from ..model import TACSModel
from ..train import _autocast_context, unpack_batch


def preload_pool_tensors(candidate_dataset: Any, batch_size: int = 64) -> tuple[Tensor, Tensor]:
    """Load the complete candidate pool images/targets once into CPU RAM."""
    loader = DataLoader(candidate_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    imgs, tgts = [], []
    for x, y in loader:
        imgs.append(x)
        tgts.append(y)
    return torch.cat(imgs, dim=0), torch.cat(tgts, dim=0)


@torch.no_grad()
def _encode_pool_banks(
    model: TACSModel,
    pool_images_cpu: Tensor,
    device: torch.device,
    batch_size: int = 32,
    amp_enabled: bool = False,
) -> tuple[Tensor, Tensor]:
    """Encode full pool selector embeddings [N, D] and task patch tokens [N, L*D]."""
    enc = model.selector.encoder
    task_net = model.task_network
    enc_was_train = enc.training
    task_was_train = task_net.training
    enc.eval()
    task_net.eval()

    sel_embs: list[Tensor] = []
    patch_embs: list[Tensor] = []
    n = pool_images_cpu.size(0)
    for start in range(0, n, batch_size):
        chunk = pool_images_cpu[start : start + batch_size].to(device, non_blocking=True)
        with _autocast_context(device, amp_enabled):
            sel_embs.append(enc(chunk).detach())
            if hasattr(task_net, "backbone") and hasattr(task_net.backbone, "patch_embed"):
                p = task_net.backbone.patch_embed(chunk)
                if p.ndim == 4:
                    p = p.flatten(1, 2)
            elif hasattr(task_net, "_patch_tokens"):
                p = task_net._patch_tokens(chunk)
            else:
                raise TypeError(f"Task network {type(task_net)} does not expose patch_embed/_patch_tokens")
            patch_embs.append(p.detach().flatten(1))

    enc.train(enc_was_train)
    task_net.train(task_was_train)
    return torch.cat(sel_embs, dim=0), torch.cat(patch_embs, dim=0)


def _sample_gumbel_like(scores: Tensor, eps: float = 1e-10) -> Tensor:
    """Sample Gumbel(0, 1) noise via Eq. (4): g = -log(-log(u))."""
    u = torch.rand(scores.shape, device=scores.device, dtype=torch.float32)
    u = u.clamp(min=eps, max=1.0 - eps)
    return -torch.log(-torch.log(u))


def _forward_paper_microbatch(
    model: TACSModel,
    query: Tensor,
    target: Tensor,
    pool_images_cpu: Tensor,
    candidate_bank: Tensor,
    pool_patches_flat: Tensor,
    device: torch.device,
    tau: float,
    *,
    live_candidate_grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Forward one microbatch following Paper Eqs. (1), (4)-(8).

    Returns (context_logits, no_context_logits, scores, chosen_idx).
    """
    bsz = query.size(0)
    num_candidates = candidate_bank.size(0)

    q_emb = model.selector.encoder(query)  # [B, D]
    raw_scores = torch.matmul(q_emb, candidate_bank.T)  # [B, N_c], Eq. (1)

    g = _sample_gumbel_like(raw_scores)  # [B, N_c], Eq. (4)
    chosen_idx = ((raw_scores.detach().float() + g) / tau).argmax(dim=-1)  # [B]

    selected_context = pool_images_cpu[chosen_idx.cpu()].to(device, non_blocking=True)

    # Carry live gradient into selector.encoder via BOTH z_q and z_c^{chosen}
    if live_candidate_grad and torch.is_grad_enabled():
        live_c_emb = model.selector.encoder(selected_context)  # [B, D]
        bank_chosen = candidate_bank[chosen_idx]  # [B, D]
        delta = (q_emb * (live_c_emb - bank_chosen)).sum(dim=-1)  # [B]
        scores = raw_scores + F.one_hot(chosen_idx, num_classes=num_candidates).to(raw_scores.dtype) * delta.unsqueeze(1)
    else:
        scores = raw_scores

    # Exact Straight-Through Gumbel-Softmax in patch-embedding space (Eq. 5-6)
    if torch.is_grad_enabled():
        soft_w = F.softmax((scores.float() + g) / tau, dim=-1)  # [B, N_c]
        soft_patches_flat = torch.matmul(soft_w.to(pool_patches_flat.dtype), pool_patches_flat)
        embed_dim = q_emb.size(-1)
        num_patches = pool_patches_flat.size(-1) // embed_dim
        soft_patches = soft_patches_flat.view(bsz, num_patches, embed_dim)
        context_patch_proxy = soft_patches - soft_patches.detach()
    else:
        context_patch_proxy = None

    context_logits = model.task_network(
        query,
        selected_context,
        context_patch_proxy=context_patch_proxy,
    )
    # Eq. (8): query-only branch is detached and used purely for reward baseline
    with torch.no_grad():
        no_context_logits = model.task_network(query)

    return context_logits, no_context_logits, scores, chosen_idx


def _train_paper_tacs_epoch_impl(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    pool_images_cpu: Tensor,
    scaler: torch.amp.GradScaler | None = None,
    amp_enabled: bool = False,
    gradient_accumulation_steps: int = 16,
    policy_weight: float = 1.0,
    tau: float = 0.1,
    bank_batch_size: int = 32,
    live_candidate_grad: bool = True,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Train 1 epoch of paper-faithful TACS with exact batch-64 advantage."""
    if not isinstance(model, TACSModel):
        raise TypeError("Paper TACS training requires TACSModel")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if tau <= 0:
        raise ValueError("tau must be positive")

    model.train()
    model.selector.temperature = tau
    iterator = iter(loader)

    total = correct = steps = 0
    loss_sum = task_sum = policy_sum = reward_sum = 0.0
    replay_max_delta = 0.0
    bank_time = 0.0
    loop_started = time.perf_counter()

    while batches := list(islice(iterator, gradient_accumulation_steps)):
        # Refresh candidate pool embeddings & patch tokens before every optimizer step
        t_bank = time.perf_counter()
        candidate_bank, pool_patches_flat = _encode_pool_banks(
            model,
            pool_images_cpu,
            device,
            batch_size=bank_batch_size,
            amp_enabled=amp_enabled,
        )
        bank_time += time.perf_counter() - t_bank

        # Pass 1 (no_grad): collect rewards over the full logical batch (e.g. 64)
        records = []
        rewards = []
        with torch.no_grad():
            for batch in batches:
                q_cpu, y_cpu, _ = unpack_batch(batch)
                rng, buffers = capture_rng(), capture_buffers(model)
                q = q_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                with _autocast_context(device, amp_enabled):
                    ctx_logits, nc_logits, _, chosen_idx = _forward_paper_microbatch(
                        model,
                        q,
                        y,
                        pool_images_cpu,
                        candidate_bank,
                        pool_patches_flat,
                        device,
                        tau,
                        live_candidate_grad=False,
                    )
                    r = (
                        F.cross_entropy(nc_logits.float(), y, reduction="none")
                        - F.cross_entropy(ctx_logits.float(), y, reduction="none")
                    ).detach()
                if not bool(torch.isfinite(r).all()):
                    raise ValueError("Non-finite reward in paper TACS pass 1")
                records.append((q_cpu, y_cpu, rng, buffers, r.cpu(), chosen_idx.cpu()))
                rewards.append(r.cpu())

        end_rng, end_buffers = capture_rng(), capture_buffers(model)
        reward_window = torch.cat(rewards, dim=0)  # [effective_batch]
        advantage_window = (reward_window - reward_window.mean()) / (
            reward_window.std(unbiased=False) + eps
        )
        window_total = int(reward_window.numel())

        # Pass 2 (with grad): exact replay with batch-64 standardized advantage
        optimizer.zero_grad(set_to_none=True)
        offset = 0
        try:
            for q_cpu, y_cpu, rng, buffers, expected_r, expected_idx in records:
                restore_rng(rng)
                restore_buffers(model, buffers)
                q = q_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                count = int(y.size(0))
                adv = advantage_window[offset : offset + count].to(device, non_blocking=True)
                offset += count

                with _autocast_context(device, amp_enabled):
                    ctx_logits, nc_logits, scores, chosen_idx = _forward_paper_microbatch(
                        model,
                        q,
                        y,
                        pool_images_cpu,
                        candidate_bank,
                        pool_patches_flat,
                        device,
                        tau,
                        live_candidate_grad=live_candidate_grad,
                    )
                    ce_ctx = F.cross_entropy(ctx_logits, y, reduction="none")
                    ce_nc = F.cross_entropy(nc_logits.detach(), y, reduction="none")
                    current_r = (ce_nc - ce_ctx).detach().float().cpu()
                    delta = float((current_r - expected_r).abs().max().item())
                    replay_max_delta = max(replay_max_delta, delta)
                    if not torch.equal(chosen_idx.cpu(), expected_idx):
                        raise RuntimeError("Paper TACS replay changed sampled actions")

                    # Eq. (6): differentiable task loss
                    task_loss = ce_ctx.mean()
                    # Eq. (9): policy gradient over pi(a|o) = softmax(s(o))
                    log_probs = F.log_softmax(scores.float(), dim=-1)
                    chosen_logp = log_probs.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)
                    policy_loss = -(chosen_logp * adv.float()).mean()
                    # Eq. (10): joint objective
                    total_loss = task_loss + policy_weight * policy_loss
                    scaled_loss = total_loss * (count / window_total)

                if not bool(torch.isfinite(scaled_loss)):
                    raise ValueError("Non-finite loss in paper TACS pass 2")
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_sum += float(total_loss.detach().item()) * count
                task_sum += float(task_loss.detach().item()) * count
                policy_sum += float(policy_loss.detach().item()) * count
                reward_sum += float(current_r.sum().item())
                correct += int((ctx_logits.argmax(dim=-1) == y).sum().item())
                total += count
        finally:
            restore_rng(end_rng)
            restore_buffers(model, end_buffers)

        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1

    elapsed = time.perf_counter() - loop_started
    return {
        "loss": round(loss_sum / max(1, total), 4),
        "task_loss": round(task_sum / max(1, total), 4),
        "policy_loss": round(policy_sum / max(1, total), 4),
        "mean_reward": round(reward_sum / max(1, total), 6),
        "accuracy": round(correct / max(1, total), 4),
        "throughput": round(total / max(1e-5, elapsed), 2),
        "time": round(elapsed, 2),
        "end_to_end_time_s": round(elapsed, 4),
        "model_time_s": round(elapsed - bank_time, 4),
        "selection_precompute_time_s": round(bank_time, 4),
        "latency_ms_per_query": round(elapsed * 1000 / max(1, total), 4),
        "optimizer_steps": steps,
        "replay_max_reward_delta": round(replay_max_delta, 6),
    }


def train_paper_tacs_epoch(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, float | None]:
    """Train one paper-faithful TACS epoch with peak memory monitoring."""
    with PeakMemoryMonitor(device) as memory_monitor:
        result = _train_paper_tacs_epoch_impl(model, loader, optimizer, device, **kwargs)
    return {**result, **memory_monitor.result().as_dict()}


@torch.no_grad()
def evaluate_paper_tacs(
    model: TACSModel,
    loader: DataLoader,
    device: torch.device,
    *,
    pool_images_cpu: Tensor,
    pool_targets_cpu: Tensor,
    amp_enabled: bool = False,
    bank_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate paper-faithful TACS (Eq. 3: deterministic argmax over full pool)."""
    model.eval()
    candidate_bank, _ = _encode_pool_banks(
        model,
        pool_images_cpu,
        device,
        batch_size=bank_batch_size,
        amp_enabled=amp_enabled,
    )

    total = correct = nc_correct = helped = hurt = same_cls = 0
    loss_sum = 0.0
    chosen_all: list[int] = []

    for batch in loader:
        q_cpu, y_cpu, _ = unpack_batch(batch)
        q = q_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)
        with _autocast_context(device, amp_enabled):
            q_emb = model.selector.encoder(q)
            scores = torch.matmul(q_emb, candidate_bank.T)  # Eq. (1)
            chosen = scores.argmax(dim=-1)  # Eq. (3)
            ctx = pool_images_cpu[chosen.cpu()].to(device, non_blocking=True)
            ctx_logits = model.task_network(q, ctx)
            nc_logits = model.task_network(q)
            loss = F.cross_entropy(ctx_logits, y, reduction="sum")

        chosen_list = chosen.cpu().tolist()
        chosen_all.extend(chosen_list)
        same_cls += sum(
            1 for c, yt in zip(chosen_list, y_cpu.tolist()) if int(pool_targets_cpu[c]) == int(yt)
        )
        ctx_ok = ctx_logits.argmax(dim=-1) == y
        nc_ok = nc_logits.argmax(dim=-1) == y
        correct += int(ctx_ok.sum().item())
        nc_correct += int(nc_ok.sum().item())
        helped += int((ctx_ok & ~nc_ok).sum().item())
        hurt += int((~ctx_ok & nc_ok).sum().item())
        loss_sum += float(loss.item())
        total += int(y.size(0))

    return {
        "loss": round(loss_sum / max(1, total), 4),
        "accuracy": round(correct / max(1, total), 4),
        "no_context_accuracy": round(nc_correct / max(1, total), 4),
        "context_helped": helped,
        "context_hurt": hurt,
        "unique_contexts": len(set(chosen_all)),
        "same_class_rate": round(same_cls / max(1, total), 4),
    }
