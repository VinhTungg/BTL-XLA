"""Two-Stage Improved v2 training engine (Exact ST Patch Grad + Residual Prior + RLOO + LLRD + EMA).

Combines:
- Exact Straight-Through Gumbel-Softmax in patch-embedding space (fixing the cross-space proxy).
- Residual Stage-1/Stage-2 cosine scoring: w_frozen * frozen_cos + exp(logit_scale) * selector_cos.
- Fresh candidate & patch-token banks every optimizer step + live candidate gradients (z_q & z_c).
- RLOO multi-context advantage per query (variance-free at small microbatch sizes).
- Layer-wise LR decay (LLRD) for DINOv3 ViT-S/16 + Polyak Weight EMA + clean CE (no over-smoothing).
"""
from __future__ import annotations

import copy
import re
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..metrics import PeakMemoryMonitor
from ..model import TACSModel
from ..train import _autocast_context, unpack_batch
from .improved import _sample_distinct_indices, scheduled_policy_weight, scheduled_temperature
from .paper_tacs import _encode_pool_banks, _sample_gumbel_like


class ModelEMA:
    """Exponential Moving Average of model parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_val in ema_state.items():
            src_val = model_state[key].detach()
            if ema_val.is_floating_point():
                ema_val.mul_(d).add_(src_val.to(ema_val.dtype), alpha=1.0 - d)
            else:
                ema_val.copy_(src_val)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "module_state_dict": self.module.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.module.load_state_dict(state["module_state_dict"], strict=True)


def _layer_id_for_vit_param(subname: str, num_layers: int = 12) -> int:
    """Return layer index in [0 .. num_layers+1] for LLRD on DINOv3 Eva / ViT."""
    if subname.startswith(("patch_embed", "cls_token", "reg_token", "pos_embed", "rope")):
        return 0
    m = re.match(r"blocks\.(\d+)\.", subname)
    if m:
        return min(num_layers, int(m.group(1)) + 1)
    # Final norm / head layers live at the top
    return num_layers + 1


def build_llrd_optimizer_and_scheduler(
    model: TACSModel,
    *,
    backbone_lr: float = 1e-4,
    selector_lr: float = 5e-5,
    head_lr: float = 3e-4,
    llrd_decay: float = 0.75,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 0.0,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Build AdamW with layer-wise learning rate decay for DINOv3 TACSModel."""
    num_task_blocks = len(getattr(getattr(model.task_network, "backbone", None), "blocks", []))
    num_sel_blocks = len(getattr(getattr(model.selector.encoder, "model", None), "blocks", []))

    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_wd = (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(k in name for k in ("cls_token", "reg_token", "pos_embed", "context_role_embedding", "logit_scale", "frozen_prior_weight", "gamma"))
        )
        wd = 0.0 if no_wd else weight_decay

        if name.startswith("task_network.backbone.") and num_task_blocks > 0:
            sub = name[len("task_network.backbone.") :]
            lid = _layer_id_for_vit_param(sub, num_task_blocks)
            scale = llrd_decay ** max(0, (num_task_blocks + 1) - lid)
            lr = backbone_lr * scale
        elif name.startswith("selector.encoder.model.") and num_sel_blocks > 0:
            sub = name[len("selector.encoder.model.") :]
            lid = _layer_id_for_vit_param(sub, num_sel_blocks)
            scale = llrd_decay ** max(0, (num_sel_blocks + 1) - lid)
            lr = selector_lr * scale
        elif name.startswith(("task_network.head.", "task_network.context_role_embedding", "selector.logit_scale", "selector.frozen_prior_weight")):
            lr = head_lr
        elif name.startswith("selector."):
            lr = selector_lr
        else:
            lr = backbone_lr

        key = (round(lr, 12), wd)
        grouped.setdefault(key, []).append(param)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(grouped.items(), key=lambda x: (-x[0][0], x[0][1]))
    ]
    optimizer = torch.optim.AdamW(param_groups)

    cosine_epochs = max(1, epochs - warmup_epochs)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=min_lr
    )
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
        )
    else:
        scheduler = cosine_scheduler
    return optimizer, scheduler


def _train_improved_v2_epoch_impl(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    pool_images_cpu: Tensor,
    ema: ModelEMA | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp_enabled: bool = False,
    gradient_accumulation_steps: int = 8,
    policy_weight: float = 0.5,
    aux_query_weight: float = 0.5,
    entropy_weight: float = 0.005,
    label_smoothing: float = 0.0,
    rloo_samples: int = 2,
    live_candidate_grad: bool = True,
    bank_batch_size: int = 32,
    eps: float = 1e-6,
) -> dict[str, float]:
    if not isinstance(model, TACSModel):
        raise TypeError("Improved v2 training requires TACSModel")
    if gradient_accumulation_steps < 1 or rloo_samples < 2:
        raise ValueError("Invalid accumulation or rloo_samples")

    model.train()
    tau = float(model.selector.temperature)
    num_batches = len(loader)
    final_window_size = num_batches % gradient_accumulation_steps

    optimizer.zero_grad(set_to_none=True)
    candidate_bank = pool_patches_flat = None
    bank_time = 0.0
    loop_started = time.perf_counter()

    total_loss = total_task = total_policy = total_entropy = total_reward = 0.0
    correct = total = optimizer_steps = 0

    for batch_index, batch in enumerate(loader, start=1):
        # Refresh candidate selector embeddings & task patch tokens every optimizer step
        if candidate_bank is None or (batch_index - 1) % gradient_accumulation_steps == 0:
            t_b = time.perf_counter()
            candidate_bank, pool_patches_flat = _encode_pool_banks(
                model,
                pool_images_cpu,
                device,
                batch_size=bank_batch_size,
                amp_enabled=amp_enabled,
            )
            bank_time += time.perf_counter() - t_b

        query, target, _ = unpack_batch(batch)
        query = query.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        bsz = query.size(0)

        cand_positions = batch["candidate_positions"].to(device, non_blocking=True)  # [B, K]
        frozen_prior = batch.get("similarity_scores")
        if frozen_prior is not None:
            frozen_prior = frozen_prior.to(device, non_blocking=True)  # [B, K]
        cand_embs = candidate_bank[cand_positions]  # [B, K, D]

        with _autocast_context(device, amp_enabled):
            q_emb = model.selector.encoder(query)  # [B, D]
            raw_scores = model.selector._compute_scores(q_emb, cand_embs, frozen_prior=frozen_prior)  # [B, K]

            # Sample M distinct local indices (m=0 via Gumbel-Max, m=1..M-1 without replacement)
            g = _sample_gumbel_like(raw_scores)
            first_idx = ((raw_scores.detach().float() + g) / tau).argmax(dim=-1, keepdim=True)  # [B, 1]
            m = min(rloo_samples, raw_scores.size(-1))
            if m > 1:
                probs_rem = F.softmax(raw_scores.detach().float(), dim=-1).scatter(1, first_idx, 0.0)
                row_sums = probs_rem.sum(dim=-1, keepdim=True)
                fallback = torch.ones_like(probs_rem).scatter(1, first_idx, 0.0)
                probs_rem = torch.where(row_sums > 1e-8, probs_rem, fallback)
                probs_rem = probs_rem / probs_rem.sum(dim=-1, keepdim=True)
                extra_idx = torch.multinomial(probs_rem, num_samples=m - 1, replacement=False)
                sampled_local = torch.cat([first_idx, extra_idx], dim=-1)  # [B, M]
            else:
                sampled_local = first_idx

            sampled_pool_pos = cand_positions.gather(1, sampled_local)  # [B, M]
            flat_ctx = pool_images_cpu[sampled_pool_pos.reshape(-1).cpu()].to(device, non_blocking=True)
            ctx_images = flat_ctx.reshape(bsz, m, *query.shape[1:])

            # Live candidate gradients into selector.encoder via BOTH z_q and sampled z_c
            if live_candidate_grad:
                live_embs = model.selector.encoder(flat_ctx).reshape(bsz, m, -1)
                updated_cand_embs = cand_embs.clone().to(live_embs.dtype)
                scatter_idx = sampled_local.unsqueeze(-1).expand(-1, -1, live_embs.shape[-1])
                updated_cand_embs = updated_cand_embs.scatter(1, scatter_idx, live_embs)
                scores = model.selector._compute_scores(q_emb, updated_cand_embs, frozen_prior=frozen_prior)
            else:
                scores = raw_scores

            # Exact Straight-Through Gumbel-Softmax in patch-embedding space (over top-K candidates)
            soft_w = F.softmax((scores.float() + g) / tau, dim=-1)  # [B, K]
            embed_dim = q_emb.size(-1)
            num_patches = pool_patches_flat.size(-1) // embed_dim
            soft_patch_list = [
                torch.matmul(
                    soft_w[b].to(pool_patches_flat.dtype),
                    pool_patches_flat[cand_positions[b]],
                )
                for b in range(bsz)
            ]
            soft_patches = torch.stack(soft_patch_list, dim=0).view(bsz, num_patches, embed_dim)
            context_patch_proxy = soft_patches - soft_patches.detach()

            # Primary paired pass (exact ST patch gradient) + query-only anchor pass
            ctx_logits_0 = model.task_network(
                query,
                ctx_images[:, 0],
                context_patch_proxy=context_patch_proxy,
            )
            nc_logits = model.task_network(query)

            loss_ctx_0 = F.cross_entropy(ctx_logits_0, target, reduction="none", label_smoothing=label_smoothing)
            loss_nc = F.cross_entropy(nc_logits, target, reduction="none", label_smoothing=label_smoothing)

            # RLOO rewards (raw CE, detached)
            ce_nc_raw = F.cross_entropy(nc_logits.detach().float(), target, reduction="none")
            rewards_list = [ce_nc_raw - F.cross_entropy(ctx_logits_0.detach().float(), target, reduction="none")]
            with torch.no_grad():
                for s_idx in range(1, m):
                    extra_logits = model.task_network(query, ctx_images[:, s_idx])
                    rewards_list.append(ce_nc_raw - F.cross_entropy(extra_logits.float(), target, reduction="none"))

            rewards = torch.stack(rewards_list, dim=-1).detach()  # [B, M]
            baseline = (rewards.sum(dim=-1, keepdim=True) - rewards) / max(1, m - 1)
            advantage = rewards - baseline
            adv_std = advantage.std(unbiased=False)
            if float(adv_std.item()) > eps:
                advantage = advantage / (adv_std + eps)

            log_probs = F.log_softmax(scores.float(), dim=-1)
            chosen_logp = log_probs.gather(1, sampled_local)  # [B, M]
            policy_loss = -(chosen_logp * advantage.float()).mean()

            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            if entropy_weight > 0.0:
                policy_loss = policy_loss - entropy_weight * entropy

            task_loss = loss_ctx_0.mean()
            loss = task_loss + policy_weight * policy_loss
            if aux_query_weight > 0.0:
                loss = loss + aux_query_weight * loss_nc.mean()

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
            if ema is not None:
                ema.update(model)
            optimizer_steps += 1

        total_loss += float(loss.detach().item()) * bsz
        total_task += float(task_loss.detach().item()) * bsz
        total_policy += float(policy_loss.detach().item()) * bsz
        total_entropy += float(entropy.detach().item()) * bsz
        total_reward += float(rewards[:, 0].sum().item())
        correct += int((ctx_logits_0.argmax(dim=-1) == target).sum().item())
        total += bsz

    elapsed = time.perf_counter() - loop_started
    return {
        "loss": round(total_loss / max(1, total), 4),
        "task_loss": round(total_task / max(1, total), 4),
        "policy_loss": round(total_policy / max(1, total), 4),
        "policy_entropy": round(total_entropy / max(1, total), 4),
        "mean_reward": round(total_reward / max(1, total), 6),
        "accuracy": round(correct / max(1, total), 4),
        "throughput": round(total / max(1e-5, elapsed), 2),
        "time": round(elapsed, 2),
        "end_to_end_time_s": round(elapsed, 4),
        "model_time_s": round(elapsed - bank_time, 4),
        "selection_precompute_time_s": round(bank_time, 4),
        "latency_ms_per_query": round(elapsed * 1000 / max(1, total), 4),
        "optimizer_steps": optimizer_steps,
    }


def train_improved_v2_epoch(
    model: TACSModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    **kwargs: Any,
) -> dict[str, float | None]:
    """Train one Improved v2 epoch with peak memory monitoring."""
    with PeakMemoryMonitor(device) as memory_monitor:
        result = _train_improved_v2_epoch_impl(model, loader, optimizer, device, **kwargs)
    return {**result, **memory_monitor.result().as_dict()}


@torch.no_grad()
def evaluate_improved_v2(
    model: TACSModel,
    loader: DataLoader,
    device: torch.device,
    *,
    pool_images_cpu: Tensor,
    pool_targets_cpu: Tensor,
    amp_enabled: bool = False,
    bank_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate Two-Stage Improved v2 using its learned residual cosine selector."""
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
        cand_positions = batch["candidate_positions"].to(device, non_blocking=True)
        frozen_prior = batch.get("similarity_scores")
        if frozen_prior is not None:
            frozen_prior = frozen_prior.to(device, non_blocking=True)
        cand_embs = candidate_bank[cand_positions]

        with _autocast_context(device, amp_enabled):
            q_emb = model.selector.encoder(q)
            scores = model.selector._compute_scores(q_emb, cand_embs, frozen_prior=frozen_prior)
            local_idx = scores.argmax(dim=-1)
            pool_pos = cand_positions.gather(1, local_idx.unsqueeze(1)).squeeze(1)
            ctx = pool_images_cpu[pool_pos.cpu()].to(device, non_blocking=True)
            ctx_logits = model.task_network(q, ctx)
            nc_logits = model.task_network(q)
            loss = F.cross_entropy(ctx_logits, y, reduction="sum")

        chosen_list = pool_pos.cpu().tolist()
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

    fw = (
        round(float(model.selector.frozen_prior_weight.clamp(0.0, 50.0).item()), 4)
        if model.selector.frozen_prior_weight is not None
        else 0.0
    )
    ls = (
        round(float(model.selector.logit_scale.exp().clamp(1.0, 100.0).item()), 4)
        if model.selector.logit_scale is not None
        else 0.0
    )
    return {
        "loss": round(loss_sum / max(1, total), 4),
        "accuracy": round(correct / max(1, total), 4),
        "no_context_accuracy": round(nc_correct / max(1, total), 4),
        "context_helped": helped,
        "context_hurt": hurt,
        "unique_contexts": len(set(chosen_all)),
        "same_class_rate": round(same_cls / max(1, total), 4),
        "frozen_prior_weight": fw,
        "selector_logit_scale": ls,
    }
