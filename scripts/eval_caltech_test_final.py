"""Final independent test evaluation on Caltech-101 (5,647 test images).

Evaluates locked checkpoints strictly in eval mode without weight updates:
1. Independent No-context baseline (seed44_full100_v1)
2. Original Two-Stage baseline (seed44_full100_v1, dot top-1)
3. Improved Two-Stage B1-B5 (seed44_improved_b1b5_v1, selector cosine top-1)
4. Improved Two-Stage B1-B5 without context (same weights ablation)
5. Improved Two-Stage B1-B5 + D3 (hybrid cosine top-1)
6. Improved Two-Stage B1-B5 + D3 (frozen cosine top-1)

Reports Overall Accuracy, Mean-per-Class Accuracy (mAcc, paper Table 2 metric),
Mean Cross-Entropy, selection diagnostics, and paired McNemar statistics.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from tacs.baselines import BaselineModel
from tacs.caltech.data import CaltechImages, atomic_json, digest, prepare, transforms
from tacs.model import TACSModel, create_task_network, create_vision_encoder


def compute_macc(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 101) -> float:
    per_class = []
    for c in range(num_classes):
        mask = targets == c
        cnt = int(mask.sum().item())
        if cnt > 0:
            per_class.append(float((preds[mask] == targets[mask]).float().mean().item()))
    return sum(per_class) / len(per_class)


def mcnemar_stats(preds_a: torch.Tensor, preds_b: torch.Tensor, targets: torch.Tensor) -> dict:
    """Compare B against A: b_only = B right & A wrong, a_only = A right & B wrong."""
    a_ok = preds_a == targets
    b_ok = preds_b == targets
    b_only = int((b_ok & ~a_ok).sum().item())
    a_only = int((a_ok & ~b_ok).sum().item())
    n_disc = b_only + a_only
    if n_disc == 0:
        p_val = 1.0
        chi2 = 0.0
    else:
        # Continuity-corrected McNemar chi-square (df=1) -> erfc(sqrt(chi2/2))
        chi2 = (max(0.0, abs(b_only - a_only) - 1.0) ** 2) / n_disc
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return dict(
        b_helped=b_only,
        b_hurt=a_only,
        net_images=b_only - a_only,
        chi2_cc=round(chi2, 4),
        p_value=round(p_val, 6),
    )


@torch.no_grad()
def encode_loader(
    encoder: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    embs, tgts = [], []
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            e = encoder(imgs)
        e = e.float()
        if normalize:
            e = F.normalize(e, dim=-1)
        embs.append(e.cpu())
        tgts.append(y)
    return torch.cat(embs, dim=0), torch.cat(tgts, dim=0)


@torch.no_grad()
def eval_no_context_loader(
    task_net: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> torch.Tensor:
    logits_list = []
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            out = task_net(imgs)
        logits_list.append(out.float().cpu())
    return torch.cat(logits_list, dim=0)


@torch.no_grad()
def eval_paired_loader(
    task_net: torch.nn.Module,
    test_loader: DataLoader,
    pool_images_cpu: torch.Tensor,
    chosen_pool_pos: list[int],
    device: torch.device,
    amp: bool,
) -> torch.Tensor:
    logits_list = []
    offset = 0
    for imgs, _ in test_loader:
        bsz = imgs.size(0)
        pos = chosen_pool_pos[offset : offset + bsz]
        offset += bsz
        imgs = imgs.to(device, non_blocking=True)
        ctx = pool_images_cpu[pos].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            out = task_net(imgs, ctx)
        logits_list.append(out.float().cpu())
    return torch.cat(logits_list, dim=0)


def summarize_row(
    name: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    chosen: list[int] | None = None,
    pool_targets: torch.Tensor | None = None,
) -> dict:
    preds = logits.argmax(dim=-1)
    n = int(len(targets))
    correct = int((preds == targets).sum().item())
    acc = correct / n
    macc = compute_macc(preds, targets, 101)
    ce = float(F.cross_entropy(logits, targets).item())
    row = dict(
        method=name,
        correct=correct,
        total=n,
        accuracy_pct=round(acc * 100.0, 2),
        macc_pct=round(macc * 100.0, 2),
        mean_ce=round(ce, 4),
    )
    if chosen is not None and pool_targets is not None:
        unique_cnt = len(set(chosen))
        same_cls = sum(1 for i, c in enumerate(chosen) if int(pool_targets[c]) == int(targets[i]))
        row["unique_contexts"] = unique_cnt
        row["same_class_rate_pct"] = round(same_cls / n * 100.0, 2)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--orig-root", type=Path, default=Path("artifacts/caltech_demo/seed44_full100_v1"))
    parser.add_argument("--imp-root", type=Path, default=Path("artifacts/caltech_demo/seed44_improved_b1b5_v1"))
    parser.add_argument("--paper-root", type=Path, default=Path("artifacts/caltech_demo/seed44_tacs_paper_v1"))
    parser.add_argument("--v2-root", type=Path, default=Path("artifacts/caltech_demo/seed44_two_stage_v2"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/caltech_demo/caltech101_test5647_all5models.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device} | AMP={amp} | batch_size={args.batch_size}", flush=True)

    inventory, split = prepare(args.data_root, args.orig_root / "split.json", download=False)
    eval_ds = CaltechImages(args.data_root, inventory, transforms(train=False))

    pool_ds = Subset(eval_ds, split["candidate_pool"])
    test_ds = Subset(eval_ds, split["test"])
    pool_loader = DataLoader(pool_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Caltech-101 TEST evaluation: pool={len(pool_ds)}, test={len(test_ds)}", flush=True)

    # Preload 606 pool tensors in CPU RAM (~475 MB) for instant context indexing
    pool_imgs_list, pool_tgts_list = [], []
    for imgs, tgts in pool_loader:
        pool_imgs_list.append(imgs)
        pool_tgts_list.append(tgts)
    pool_images_cpu = torch.cat(pool_imgs_list, dim=0)
    pool_targets = torch.cat(pool_tgts_list, dim=0)

    # Paths & hashes
    nc_ckpt = args.orig_root / "no_context/checkpoint_best.pt"
    enc_ckpt = args.orig_root / "no_context/best_encoder.pt"
    orig_ts_ckpt = args.orig_root / "two_stage/checkpoint_best.pt"
    imp_ts_ckpt = args.imp_root / "two_stage_improved/checkpoint_best.pt"
    paper_ckpt = args.paper_root / "tacs_paper/checkpoint_best.pt"
    v2_ckpt = args.v2_root / "two_stage_v2/checkpoint_best.pt"

    # 1. Frozen DINOv3 retriever -> top-32 stage 1 assignments
    print("Step 1/5: Stage-1 frozen DINOv3 retrieval for 5,647 test images...", flush=True)
    frozen_enc = create_vision_encoder("dinov3_vits16", 384, pretrained=False).to(device).eval()
    frozen_enc.load_state_dict(torch.load(enc_ckpt, map_location="cpu", weights_only=True)["encoder_state_dict"], strict=True)
    pool_frz, _ = encode_loader(frozen_enc, pool_loader, device, amp=False, normalize=True)
    test_frz, test_targets = encode_loader(frozen_enc, test_loader, device, amp=False, normalize=True)
    sim_all = test_frz @ pool_frz.T  # [5647, 606]
    topk_vals, topk_idx = sim_all.topk(32, dim=-1)  # [5647, 32]
    frozen_top1_pos = topk_idx[:, 0].tolist()
    del frozen_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Independent No-context baseline
    print("Step 2/5: Evaluating Independent No-context baseline...", flush=True)
    nc_model = BaselineModel(
        101, 384, "no_context",
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
    ).to(device).eval()
    nc_model.load_state_dict(torch.load(nc_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    nc_logits = eval_no_context_loader(nc_model.task_network, test_loader, device, amp)
    del nc_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Original Two-Stage (dot top-1)
    print("Step 3/5: Evaluating Original Two-Stage (seed44_full100_v1)...", flush=True)
    orig_model = TACSModel(
        101, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="dot",
    ).to(device).eval()
    orig_model.load_state_dict(torch.load(orig_ts_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    orig_pool_sel, _ = encode_loader(orig_model.selector.encoder, pool_loader, device, amp=amp, normalize=False)
    orig_test_sel, _ = encode_loader(orig_model.selector.encoder, test_loader, device, amp=amp, normalize=False)
    orig_dot_pos = []
    for i in range(len(test_targets)):
        c_pos = topk_idx[i]
        scores = orig_pool_sel[c_pos] @ orig_test_sel[i]
        orig_dot_pos.append(int(c_pos[int(scores.argmax().item())].item()))
    orig_logits = eval_paired_loader(orig_model.task_network, test_loader, pool_images_cpu, orig_dot_pos, device, amp)
    del orig_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Improved Two-Stage B1-B5 (cosine selector top-1, no-context branch, hybrid, frozen)
    print("Step 4/5: Evaluating Improved Two-Stage B1-B5 (seed44_improved_b1b5_v1)...", flush=True)
    imp_model = TACSModel(
        101, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="cosine",
    ).to(device).eval()
    imp_model.load_state_dict(torch.load(imp_ts_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    imp_pool_sel, _ = encode_loader(imp_model.selector.encoder, pool_loader, device, amp=amp, normalize=True)
    imp_test_sel, _ = encode_loader(imp_model.selector.encoder, test_loader, device, amp=amp, normalize=True)

    imp_sel_pos, imp_hyb_pos = [], []
    for i in range(len(test_targets)):
        c_pos = topk_idx[i]
        sel_cos = imp_pool_sel[c_pos] @ imp_test_sel[i]
        hyb_score = 0.5 * topk_vals[i] + 0.5 * sel_cos
        imp_sel_pos.append(int(c_pos[int(sel_cos.argmax().item())].item()))
        imp_hyb_pos.append(int(c_pos[int(hyb_score.argmax().item())].item()))

    imp_sel_logits = eval_paired_loader(imp_model.task_network, test_loader, pool_images_cpu, imp_sel_pos, device, amp)
    imp_nc_logits = eval_no_context_loader(imp_model.task_network, test_loader, device, amp)
    imp_hyb_logits = eval_paired_loader(imp_model.task_network, test_loader, pool_images_cpu, imp_hyb_pos, device, amp)
    imp_frz_logits = eval_paired_loader(imp_model.task_network, test_loader, pool_images_cpu, frozen_top1_pos, device, amp)
    del imp_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Paper-faithful TACS Full Pool (Guo et al., CVPR 2026)
    print("Step 5/6: Evaluating Paper-faithful TACS Full Pool (seed44_tacs_paper_v1)...", flush=True)
    paper_model = TACSModel(
        101, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="dot",
    ).to(device).eval()
    paper_model.load_state_dict(torch.load(paper_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    paper_pool_sel, _ = encode_loader(paper_model.selector.encoder, pool_loader, device, amp=amp, normalize=False)
    paper_test_sel, _ = encode_loader(paper_model.selector.encoder, test_loader, device, amp=amp, normalize=False)
    paper_scores = paper_test_sel @ paper_pool_sel.T  # [5647, 606], Eq. (1) full pool
    paper_full_pos = paper_scores.argmax(dim=-1).tolist()  # Eq. (3)
    paper_logits = eval_paired_loader(paper_model.task_network, test_loader, pool_images_cpu, paper_full_pos, device, amp)
    paper_nc_logits = eval_no_context_loader(paper_model.task_network, test_loader, device, amp)
    del paper_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Two-Stage Improved v2 (Exact-ST + Residual Frozen-Selector + RLOO + LLRD + EMA)
    print("Step 6/7: Evaluating Two-Stage Improved v2 (seed44_two_stage_v2)...", flush=True)
    v2_model = TACSModel(
        101, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="cosine",
        init_logit_scale=5.0,
        use_residual_prior=True,
        init_frozen_weight=5.0,
    ).to(device).eval()
    v2_model.load_state_dict(torch.load(v2_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    v2_pool_sel, _ = encode_loader(v2_model.selector.encoder, pool_loader, device, amp=amp, normalize=True)
    v2_test_sel, _ = encode_loader(v2_model.selector.encoder, test_loader, device, amp=amp, normalize=True)
    fw = float(v2_model.selector.frozen_prior_weight.clamp(0.0, 50.0).item())
    ls = float(v2_model.selector.logit_scale.exp().clamp(1.0, 100.0).item())
    v2_pos = []
    for i in range(len(test_targets)):
        c_pos = topk_idx[i]
        sel_cos = v2_pool_sel[c_pos] @ v2_test_sel[i]
        fused = fw * topk_vals[i] + ls * sel_cos
        v2_pos.append(int(c_pos[int(fused.argmax().item())].item()))
    v2_logits = eval_paired_loader(v2_model.task_network, test_loader, pool_images_cpu, v2_pos, device, amp)
    v2_nc_logits = eval_no_context_loader(v2_model.task_network, test_loader, device, amp)
    del v2_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Step 7/7: Computing metrics and McNemar significance tests...", flush=True)
    rows = [
        summarize_row("No-context độc lập (baseline)", nc_logits, test_targets),
        summarize_row("TACS gốc đúng bài báo (tacs_paper, full pool 606)", paper_logits, test_targets, paper_full_pos, pool_targets),
        summarize_row("TACS gốc đúng bài báo (bỏ context, cùng weights)", paper_nc_logits, test_targets),
        summarize_row("Two-Stage gốc (dot top-1)", orig_logits, test_targets, orig_dot_pos, pool_targets),
        summarize_row("Two-Stage Improved v1 B1-B5 (selector cosine)", imp_sel_logits, test_targets, imp_sel_pos, pool_targets),
        summarize_row("Two-Stage Improved v1 B1-B5 + D3 (hybrid cosine)", imp_hyb_logits, test_targets, imp_hyb_pos, pool_targets),
        summarize_row("Two-Stage Improved v2 (Exact-ST+Res+LLRD+EMA)", v2_logits, test_targets, v2_pos, pool_targets),
        summarize_row("Two-Stage Improved v2 (bỏ context, cùng weights)", v2_nc_logits, test_targets),
    ]

    comparisons = dict(
        v2_vs_paper_tacs=mcnemar_stats(paper_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_indep_no_context=mcnemar_stats(nc_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_orig_two_stage=mcnemar_stats(orig_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_v1_b1b5=mcnemar_stats(imp_sel_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_v1_b1b5_d3=mcnemar_stats(imp_hyb_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_context_vs_same_weights_nc=mcnemar_stats(v2_nc_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        paper_tacs_vs_orig_two_stage=mcnemar_stats(orig_logits.argmax(-1), paper_logits.argmax(-1), test_targets),
        paper_tacs_vs_indep_no_context=mcnemar_stats(nc_logits.argmax(-1), paper_logits.argmax(-1), test_targets),
        paper_tacs_context_vs_same_weights_nc=mcnemar_stats(paper_nc_logits.argmax(-1), paper_logits.argmax(-1), test_targets),
    )

    print("\n=== CALTECH-101 INDEPENDENT TEST SET (5,647 images) ===", flush=True)
    for r in rows:
        extra = ""
        if "unique_contexts" in r:
            extra = f" | uniq={r['unique_contexts']:3d}/606 | same_cls={r['same_class_rate_pct']:5.2f}%"
        print(
            f"{r['method']:<52} | Acc={r['accuracy_pct']:6.2f}% ({r['correct']:4d}/{r['total']}) | "
            f"mAcc={r['macc_pct']:6.2f}% | CE={r['mean_ce']:.4f}{extra}",
            flush=True,
        )

    print("\n=== PAIRED MCNEMAR COMPARISONS (5,647 test images) ===", flush=True)
    for k, v in comparisons.items():
        print(f"{k:<42} | +{v['b_helped']} / -{v['b_hurt']} (net {v['net_images']:+d}) | p={v['p_value']:.6f}", flush=True)

    payload = dict(
        dataset="caltech101",
        split_role="test",
        num_queries=len(test_targets),
        pool_size=len(pool_targets),
        test_evaluated=True,
        weights_updated=False,
        device=str(device),
        amp=amp,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        v2_learned_weights=dict(frozen_prior_weight=round(fw, 4), selector_logit_scale=round(ls, 4)),
        checkpoints=dict(
            no_context_sha256=digest(nc_ckpt),
            reference_encoder_sha256=digest(enc_ckpt),
            paper_tacs_sha256=digest(paper_ckpt),
            orig_two_stage_sha256=digest(orig_ts_ckpt),
            improved_b1b5_sha256=digest(imp_ts_ckpt),
            two_stage_v2_sha256=digest(v2_ckpt),
        ),
        results=rows,
        mcnemar_comparisons=comparisons,
    )
    atomic_json(args.output, payload)
    print(f"\nSaved test report to {args.output} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
