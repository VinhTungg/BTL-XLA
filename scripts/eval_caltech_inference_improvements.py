"""Benchmark inference-time improvements (D1-D3) on verified Caltech-101 validation (505 images).

Does not update weights and does not evaluate the test split.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from tacs.baselines import BaselineModel
from tacs.caltech.data import CaltechImages, atomic_json, digest, prepare, transforms
from tacs.model import TACSModel, create_task_network, create_vision_encoder


def encode_images(encoder: torch.nn.Module, images: torch.Tensor, batch_size: int = 16, normalize: bool = False) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            emb = encoder(images[i : i + batch_size]).float()
            if normalize:
                emb = F.normalize(emb, dim=-1)
            outs.append(emb)
    return torch.cat(outs, dim=0)


def eval_single(task_net: torch.nn.Module, queries: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, len(queries), batch_size):
            outs.append(task_net(queries[i : i + batch_size]).float())
    return torch.cat(outs, dim=0)


def eval_pairs_dedup(
    task_net: torch.nn.Module,
    queries: torch.Tensor,
    pool_images: torch.Tensor,
    pair_list: list[tuple[int, int]],
    batch_size: int = 16,
) -> dict[tuple[int, int], torch.Tensor]:
    unique_pairs = sorted(set(pair_list))
    result: dict[tuple[int, int], torch.Tensor] = {}
    with torch.no_grad():
        for i in range(0, len(unique_pairs), batch_size):
            chunk = unique_pairs[i : i + batch_size]
            q_idx = [p[0] for p in chunk]
            c_idx = [p[1] for p in chunk]
            logits = task_net(queries[q_idx], pool_images[c_idx]).float().cpu()
            for pair, logit in zip(chunk, logits):
                result[pair] = logit
    return result


def summarize(name: str, logits: torch.Tensor, targets: torch.Tensor, baseline_correct: int, nc_correct: int) -> dict:
    preds = logits.argmax(dim=-1)
    correct = int((preds == targets).sum().item())
    n = int(len(targets))
    acc = correct / n
    ce = float(F.cross_entropy(logits, targets).item())
    return dict(
        method=name,
        correct=correct,
        total=n,
        accuracy=round(acc, 6),
        accuracy_pct=round(acc * 100.0, 2),
        mean_ce=round(ce, 6),
        delta_vs_two_stage_pts=round((correct - baseline_correct) / n * 100.0, 2),
        delta_vs_two_stage_imgs=correct - baseline_correct,
        delta_vs_indep_nc_pts=round((correct - nc_correct) / n * 100.0, 2),
        delta_vs_indep_nc_imgs=correct - nc_correct,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--run-root", type=Path, default=Path("artifacts/caltech_demo/seed44_full100_v1"))
    parser.add_argument("--two-stage-subdir", type=str, default="two_stage")
    parser.add_argument("--output", type=Path, default=Path("artifacts/caltech_demo/inference_improvements_val505.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | threads={args.threads} | batch_size={args.batch_size}", flush=True)

    run_root = args.run_root
    inventory, split = prepare(args.data_root, run_root / "split.json", download=False)
    eval_ds = CaltechImages(args.data_root, inventory, transforms(train=False))

    pool_indices = split["candidate_pool"]
    val_indices = split["validation"]
    print(f"Loaded Caltech-101: pool={len(pool_indices)}, val={len(val_indices)} (test NOT touched)", flush=True)

    # Load all tensors in RAM (606 + 505 = 1111 images @ 3x256x256 fp32 ~ 870MB)
    pool_loader = DataLoader(Subset(eval_ds, pool_indices), batch_size=64, shuffle=False, num_workers=0)
    val_loader = DataLoader(Subset(eval_ds, val_indices), batch_size=64, shuffle=False, num_workers=0)
    pool_imgs_list, pool_tgts_list = [], []
    for imgs, tgts in pool_loader:
        pool_imgs_list.append(imgs)
        pool_tgts_list.append(tgts)
    pool_images = torch.cat(pool_imgs_list, dim=0)
    pool_targets = torch.cat(pool_tgts_list, dim=0)

    val_imgs_list, val_tgts_list = [], []
    for imgs, tgts in val_loader:
        val_imgs_list.append(imgs)
        val_tgts_list.append(tgts)
    val_images = torch.cat(val_imgs_list, dim=0)
    val_targets = torch.cat(val_tgts_list, dim=0)
    val_images_flip = torch.flip(val_images, dims=[-1])

    # Load verified models
    ts_ckpt_path = run_root / args.two_stage_subdir / "checkpoint_best.pt"
    nc_ckpt_path = run_root / "no_context/checkpoint_best.pt"
    enc_ckpt_path = run_root / "no_context/best_encoder.pt"

    ts_payload = torch.load(ts_ckpt_path, map_location="cpu", weights_only=True)
    nc_payload = torch.load(nc_ckpt_path, map_location="cpu", weights_only=True)
    enc_payload = torch.load(enc_ckpt_path, map_location="cpu", weights_only=True)

    frozen_enc = create_vision_encoder("dinov3_vits16", 384, pretrained=False).to(device).eval()
    frozen_enc.load_state_dict(enc_payload["encoder_state_dict"], strict=True)

    scoring_mode = ts_payload.get("config", {}).get("selector_scoring_mode", "dot")
    ts_model = TACSModel(
        101, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode=scoring_mode,
    ).to(device).eval()
    ts_model.load_state_dict(ts_payload["model_state_dict"], strict=True)

    nc_model = BaselineModel(
        101, 384, "no_context",
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", 101, 384, pretrained=False, task_network_version="role_v2"),
    ).to(device).eval()
    nc_model.load_state_dict(nc_payload["model_state_dict"], strict=True)

    print("Step 1/4: Encoding pool (606) and val queries (505)...", flush=True)
    t1 = time.perf_counter()
    pool_frozen = encode_images(frozen_enc, pool_images.to(device), args.batch_size, normalize=True).cpu()
    val_frozen = encode_images(frozen_enc, val_images.to(device), args.batch_size, normalize=True).cpu()
    pool_sel = encode_images(ts_model.selector.encoder, pool_images.to(device), args.batch_size, normalize=False).cpu()
    val_sel = encode_images(ts_model.selector.encoder, val_images.to(device), args.batch_size, normalize=False).cpu()
    print(f"  Encoding done in {time.perf_counter() - t1:.1f}s", flush=True)

    # Top-32 Stage 1 retrieval
    topk = 32
    sim_all = val_frozen @ pool_frozen.T  # [505, 606]
    topk_vals, topk_idx = sim_all.topk(topk, dim=-1)  # [505, 32]

    # Compute Stage 2 scores within top-32
    N = len(val_targets)
    dot_order = []
    sel_cos_order = []
    frozen_order = []
    hybrid_order = []
    dot_weights_top5 = []

    for i in range(N):
        cand_pos = topk_idx[i]  # [32]
        cand_emb = pool_sel[cand_pos]  # [32, 384]
        q_emb = val_sel[i]  # [384]

        dot_scores = cand_emb @ q_emb  # [32]
        sel_cos = F.normalize(cand_emb, dim=-1) @ F.normalize(q_emb, dim=-1)
        frz_cos = topk_vals[i]
        hyb_scores = 0.5 * frz_cos + 0.5 * sel_cos

        dot_ord = cand_pos[dot_scores.argsort(descending=True)].tolist()
        sel_ord = cand_pos[sel_cos.argsort(descending=True)].tolist()
        frz_ord = cand_pos.tolist()
        hyb_ord = cand_pos[hyb_scores.argsort(descending=True)].tolist()

        dot_order.append(dot_ord)
        sel_cos_order.append(sel_ord)
        frozen_order.append(frz_ord)
        hybrid_order.append(hyb_ord)

        top5_vals, _ = dot_scores.topk(5)
        dot_weights_top5.append(F.softmax(top5_vals, dim=-1))

    # Diagnostics on top-1 selection diversity & same-class rate
    def sel_diag(order_list: list[list[int]]) -> dict:
        chosen = [o[0] for o in order_list]
        unique_cnt = len(set(chosen))
        same_cls = sum(1 for i, c in enumerate(chosen) if int(pool_targets[c]) == int(val_targets[i]))
        return dict(unique_contexts=unique_cnt, same_class_rate_pct=round(same_cls / N * 100.0, 2))

    print("Step 2/4: Running single-image passes (No-context independent + Two-Stage no-context branch + hflip)...", flush=True)
    t2 = time.perf_counter()
    nc_logits = eval_single(nc_model.task_network, val_images.to(device), args.batch_size).cpu()
    nc_logits_flip = eval_single(nc_model.task_network, val_images_flip.to(device), args.batch_size).cpu()
    ts_nc_logits = eval_single(ts_model.task_network, val_images.to(device), args.batch_size).cpu()
    ts_nc_logits_flip = eval_single(ts_model.task_network, val_images_flip.to(device), args.batch_size).cpu()
    print(f"  Single-image passes done in {time.perf_counter() - t2:.1f}s", flush=True)

    # Collect all unique (q_idx, pool_pos) pairs needed for original queries
    orig_pairs: list[tuple[int, int]] = []
    for i in range(N):
        for k in range(5):
            orig_pairs.append((i, dot_order[i][k]))
        for k in range(3):
            orig_pairs.append((i, frozen_order[i][k]))
            orig_pairs.append((i, hybrid_order[i][k]))
        orig_pairs.append((i, sel_cos_order[i][0]))

    print(f"Step 3/4: Evaluating {len(set(orig_pairs))} unique (query, context) pairs on Two-Stage task network...", flush=True)
    t3 = time.perf_counter()
    orig_pair_logits = eval_pairs_dedup(
        ts_model.task_network, val_images.to(device), pool_images.to(device), orig_pairs, args.batch_size
    )
    print(f"  Original paired passes done in {time.perf_counter() - t3:.1f}s", flush=True)

    # Collect unique pairs for hflip TTA (top-3 dot, top-3 hybrid, top-1 frozen)
    flip_pairs: list[tuple[int, int]] = []
    for i in range(N):
        for k in range(3):
            flip_pairs.append((i, dot_order[i][k]))
            flip_pairs.append((i, hybrid_order[i][k]))
        flip_pairs.append((i, frozen_order[i][0]))

    print(f"Step 4/4: Evaluating {len(set(flip_pairs))} unique (hflip_query, context) pairs for TTA...", flush=True)
    t4 = time.perf_counter()
    flip_pair_logits = eval_pairs_dedup(
        ts_model.task_network, val_images_flip.to(device), pool_images.to(device), flip_pairs, args.batch_size
    )
    print(f"  Hflip TTA paired passes done in {time.perf_counter() - t4:.1f}s", flush=True)

    def stack_orig(order_list: list[list[int]], k: int) -> torch.Tensor:
        return torch.stack([orig_pair_logits[(i, order_list[i][k])] for i in range(N)], dim=0)

    def stack_flip(order_list: list[list[int]], k: int) -> torch.Tensor:
        return torch.stack([flip_pair_logits[(i, order_list[i][k])] for i in range(N)], dim=0)

    dot_top1 = stack_orig(dot_order, 0)
    dot_top3_mean = torch.stack([stack_orig(dot_order, k) for k in range(3)], dim=0).mean(dim=0)
    dot_top5_w = torch.stack(
        [
            sum(dot_weights_top5[i][k] * orig_pair_logits[(i, dot_order[i][k])] for k in range(5))
            for i in range(N)
        ],
        dim=0,
    )
    sel_cos_top1 = stack_orig(sel_cos_order, 0)
    frz_top1 = stack_orig(frozen_order, 0)
    frz_top3_mean = torch.stack([stack_orig(frozen_order, k) for k in range(3)], dim=0).mean(dim=0)
    hyb_top1 = stack_orig(hybrid_order, 0)
    hyb_top3_mean = torch.stack([stack_orig(hybrid_order, k) for k in range(3)], dim=0).mean(dim=0)

    dot_top1_flip = stack_flip(dot_order, 0)
    dot_top3_flip = torch.stack([stack_flip(dot_order, k) for k in range(3)], dim=0).mean(dim=0)
    frz_top1_flip = stack_flip(frozen_order, 0)
    hyb_top3_flip = torch.stack([stack_flip(hybrid_order, k) for k in range(3)], dim=0).mean(dim=0)

    baseline_correct = int((dot_top1.argmax(-1) == val_targets).sum().item())
    nc_correct = int((nc_logits.argmax(-1) == val_targets).sum().item())

    methods = [
        ("Indep. No-context (baseline)", nc_logits),
        ("Indep. No-context + hflip TTA", 0.5 * nc_logits + 0.5 * nc_logits_flip),
        ("Two-Stage gốc (dot top-1)", dot_top1),
        ("Two-Stage bỏ context (cùng weights)", ts_nc_logits),
        ("D3a: Selector cosine top-1", sel_cos_top1),
        ("D3b: Frozen cosine top-1", frz_top1),
        ("D3c: Hybrid cosine top-1 (0.5 frz + 0.5 sel)", hyb_top1),
        ("D1a: Top-3 selector dot ensemble", dot_top3_mean),
        ("D1b: Top-3 frozen cosine ensemble", frz_top3_mean),
        ("D1c: Top-3 hybrid cosine ensemble", hyb_top3_mean),
        ("D1d: Top-3 dot + no-context anchor (0.5/0.5)", 0.5 * dot_top3_mean + 0.5 * ts_nc_logits),
        ("D1e: Top-3 hybrid + no-context anchor (0.5/0.5)", 0.5 * hyb_top3_mean + 0.5 * ts_nc_logits),
        ("D1f: Softmax-weighted top-5 dot + anchor", 0.5 * dot_top5_w + 0.5 * ts_nc_logits),
        ("D2a: Two-Stage dot top-1 + hflip TTA", 0.5 * dot_top1 + 0.5 * dot_top1_flip),
        ("D2b: Frozen top-1 + hflip TTA", 0.5 * frz_top1 + 0.5 * frz_top1_flip),
        ("D1+D2: Top-3 dot + anchor + hflip TTA", 0.25 * (dot_top3_mean + dot_top3_flip + ts_nc_logits + ts_nc_logits_flip)),
        ("D1+D2+D3: Top-3 hybrid + anchor + hflip TTA", 0.25 * (hyb_top3_mean + hyb_top3_flip + ts_nc_logits + ts_nc_logits_flip)),
    ]

    rows = [summarize(name, logits, val_targets, baseline_correct, nc_correct) for name, logits in methods]

    print("\n=== CALTECH-101 VALIDATION (505 images, NO test touched) ===", flush=True)
    for r in rows:
        print(
            f"{r['method']:<48} | {r['accuracy_pct']:6.2f}% ({r['correct']:3d}/{r['total']}) | "
            f"CE={r['mean_ce']:.4f} | dTS={r['delta_vs_two_stage_pts']:+5.2f} | dNC={r['delta_vs_indep_nc_pts']:+5.2f}",
            flush=True,
        )

    payload = dict(
        dataset="caltech101",
        split_role="validation",
        num_queries=N,
        pool_size=len(pool_indices),
        test_evaluated=False,
        weights_updated=False,
        device=str(device),
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        checkpoints=dict(
            two_stage_sha256=digest(ts_ckpt_path),
            no_context_sha256=digest(nc_ckpt_path),
            reference_encoder_sha256=digest(enc_ckpt_path),
        ),
        selection_diagnostics=dict(
            dot_top1=sel_diag(dot_order),
            selector_cosine_top1=sel_diag(sel_cos_order),
            frozen_cosine_top1=sel_diag(frozen_order),
            hybrid_cosine_top1=sel_diag(hybrid_order),
        ),
        results=rows,
    )
    atomic_json(args.output, payload)
    print(f"\nSaved report to {args.output} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
