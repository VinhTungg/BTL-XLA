"""Final independent test evaluation on Oxford-IIIT Pets (3,669 official test images).

Evaluates all 4 locked models:
1. No-context independent baseline
2. TACS Paper (full pool, exact ST patch grad, batch-64 advantage)
3. Two-Stage original baseline (dot top-1)
4. Two-Stage Improved v2 (Exact-ST + Residual Prior + RLOO + LLRD + EMA)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tacs.baselines import BaselineModel
from tacs.caltech.data import atomic_json, digest
from tacs.model import TACSModel, create_task_network, create_vision_encoder
from tacs.pets.data import NUM_CLASSES, datasets, prepare


def compute_macc(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = NUM_CLASSES) -> float:
    per_class = []
    for c in range(num_classes):
        mask = targets == c
        if int(mask.sum().item()) > 0:
            per_class.append(float((preds[mask] == targets[mask]).float().mean().item()))
    return sum(per_class) / len(per_class)


def mcnemar_stats(preds_a: torch.Tensor, preds_b: torch.Tensor, targets: torch.Tensor) -> dict:
    a_ok = preds_a == targets
    b_ok = preds_b == targets
    b_only = int((b_ok & ~a_ok).sum().item())
    a_only = int((a_ok & ~b_ok).sum().item())
    n_disc = b_only + a_only
    if n_disc == 0:
        chi2, p_val = 0.0, 1.0
    else:
        chi2 = (max(0.0, abs(b_only - a_only) - 1.0) ** 2) / n_disc
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return dict(b_helped=b_only, b_hurt=a_only, net_images=b_only - a_only, chi2_cc=round(chi2, 4), p_value=round(p_val, 6))


@torch.no_grad()
def encode_loader(encoder, loader, device, amp, normalize=False):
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
def eval_nc(task_net, loader, device, amp):
    outs = []
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            outs.append(task_net(imgs).float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_paired(task_net, loader, pool_imgs_cpu, chosen_pos, device, amp):
    outs, offset = [], 0
    for imgs, _ in loader:
        bsz = imgs.size(0)
        pos = chosen_pos[offset : offset + bsz]
        offset += bsz
        imgs = imgs.to(device, non_blocking=True)
        ctx = pool_imgs_cpu[pos].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            outs.append(task_net(imgs, ctx).float().cpu())
    return torch.cat(outs, dim=0)


def summarize(name, logits, targets, chosen=None, pool_targets=None):
    preds = logits.argmax(dim=-1)
    n = len(targets)
    correct = int((preds == targets).sum().item())
    row = dict(
        method=name,
        correct=correct,
        total=n,
        accuracy_pct=round(correct / n * 100.0, 2),
        macc_pct=round(compute_macc(preds, targets, NUM_CLASSES) * 100.0, 2),
        mean_ce=round(float(F.cross_entropy(logits, targets).item()), 4),
    )
    if chosen is not None and pool_targets is not None:
        same = sum(1 for i, c in enumerate(chosen) if int(pool_targets[c]) == int(targets[i]))
        row["unique_contexts"] = len(set(chosen))
        row["same_class_rate_pct"] = round(same / n * 100.0, 2)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--run-root", type=Path, default=Path("artifacts/pets_bench/seed44_ep50_v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/pets_bench/pets_test3669_all4models.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    if amp:
        torch.set_float32_matmul_precision("high")

    inventory, split = prepare(args.data_root, args.run_root / "split.json", download=False)
    _, pool_ds, _, test_ds = datasets(args.data_root, inventory, split)
    pool_loader = DataLoader(pool_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Oxford-IIIT Pets TEST eval: pool={len(pool_ds)}, test={len(test_ds)} | device={device}", flush=True)

    pool_imgs = torch.cat([x for x, _ in pool_loader], dim=0)
    pool_targets = torch.cat([y for _, y in pool_loader], dim=0)

    nc_ckpt = args.run_root / "no_context/checkpoint_best.pt"
    enc_ckpt = args.run_root / "no_context/best_encoder.pt"
    ts_ckpt = args.run_root / "two_stage/checkpoint_best.pt"
    paper_ckpt = args.run_root / "tacs_paper/checkpoint_best.pt"
    v2_ckpt = args.run_root / "two_stage_v2/checkpoint_best.pt"

    # Stage 1 frozen DINOv3 retrieval
    frz = create_vision_encoder("dinov3_vits16", 384, pretrained=False).to(device).eval()
    frz.load_state_dict(torch.load(enc_ckpt, map_location="cpu", weights_only=True)["encoder_state_dict"], strict=True)
    pool_frz, _ = encode_loader(frz, pool_loader, device, amp=False, normalize=True)
    test_frz, test_targets = encode_loader(frz, test_loader, device, amp=False, normalize=True)
    topk_vals, topk_idx = (test_frz @ pool_frz.T).topk(32, dim=-1)
    del frz
    if amp:
        torch.cuda.empty_cache()

    # 1. No-context
    nc_model = BaselineModel(
        NUM_CLASSES, 384, "no_context",
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", NUM_CLASSES, 384, pretrained=False, task_network_version="role_v2"),
    ).to(device).eval()
    nc_model.load_state_dict(torch.load(nc_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    nc_logits = eval_nc(nc_model.task_network, test_loader, device, amp)
    del nc_model

    # 2. Two-Stage original
    ts_model = TACSModel(
        NUM_CLASSES, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", NUM_CLASSES, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="dot",
    ).to(device).eval()
    ts_model.load_state_dict(torch.load(ts_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    ts_ps, _ = encode_loader(ts_model.selector.encoder, pool_loader, device, amp, normalize=False)
    ts_qs, _ = encode_loader(ts_model.selector.encoder, test_loader, device, amp, normalize=False)
    ts_pos = [int(topk_idx[i][int((ts_ps[topk_idx[i]] @ ts_qs[i]).argmax().item())].item()) for i in range(len(test_targets))]
    ts_logits = eval_paired(ts_model.task_network, test_loader, pool_imgs, ts_pos, device, amp)
    del ts_model

    # 3. TACS Paper
    paper_model = TACSModel(
        NUM_CLASSES, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", NUM_CLASSES, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="dot",
    ).to(device).eval()
    paper_model.load_state_dict(torch.load(paper_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    pp_ps, _ = encode_loader(paper_model.selector.encoder, pool_loader, device, amp, normalize=False)
    pp_qs, _ = encode_loader(paper_model.selector.encoder, test_loader, device, amp, normalize=False)
    pp_pos = (pp_qs @ pp_ps.T).argmax(dim=-1).tolist()
    pp_logits = eval_paired(paper_model.task_network, test_loader, pool_imgs, pp_pos, device, amp)
    pp_nc_logits = eval_nc(paper_model.task_network, test_loader, device, amp)
    del paper_model

    # 4. Two-Stage Improved v2
    v2_model = TACSModel(
        NUM_CLASSES, 384, 0.1, True,
        encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
        task_network=create_task_network("dinov3_vits16", NUM_CLASSES, 384, pretrained=False, task_network_version="role_v2"),
        selector_scoring_mode="cosine",
        init_logit_scale=5.0,
        use_residual_prior=True,
        init_frozen_weight=5.0,
    ).to(device).eval()
    v2_model.load_state_dict(torch.load(v2_ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
    v2_ps, _ = encode_loader(v2_model.selector.encoder, pool_loader, device, amp, normalize=True)
    v2_qs, _ = encode_loader(v2_model.selector.encoder, test_loader, device, amp, normalize=True)
    fw = float(v2_model.selector.frozen_prior_weight.clamp(0.0, 50.0).item())
    ls = float(v2_model.selector.logit_scale.exp().clamp(1.0, 100.0).item())
    v2_pos = [
        int(topk_idx[i][int((fw * topk_vals[i] + ls * (v2_ps[topk_idx[i]] @ v2_qs[i])).argmax().item())].item())
        for i in range(len(test_targets))
    ]
    v2_logits = eval_paired(v2_model.task_network, test_loader, pool_imgs, v2_pos, device, amp)
    v2_nc_logits = eval_nc(v2_model.task_network, test_loader, device, amp)
    del v2_model

    rows = [
        summarize("No-context độc lập (baseline)", nc_logits, test_targets),
        summarize("TACS gốc đúng bài báo (tacs_paper, full pool)", pp_logits, test_targets, pp_pos, pool_targets),
        summarize("TACS gốc đúng bài báo (bỏ context, cùng weights)", pp_nc_logits, test_targets),
        summarize("Two-Stage gốc (dot top-1)", ts_logits, test_targets, ts_pos, pool_targets),
        summarize("Two-Stage Improved v2 (Exact-ST+Res+LLRD+EMA)", v2_logits, test_targets, v2_pos, pool_targets),
        summarize("Two-Stage Improved v2 (bỏ context, cùng weights)", v2_nc_logits, test_targets),
    ]
    comparisons = dict(
        v2_vs_indep_no_context=mcnemar_stats(nc_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_paper_tacs=mcnemar_stats(pp_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_vs_orig_two_stage=mcnemar_stats(ts_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        v2_context_vs_same_weights_nc=mcnemar_stats(v2_nc_logits.argmax(-1), v2_logits.argmax(-1), test_targets),
        paper_tacs_vs_indep_no_context=mcnemar_stats(nc_logits.argmax(-1), pp_logits.argmax(-1), test_targets),
        paper_tacs_vs_orig_two_stage=mcnemar_stats(ts_logits.argmax(-1), pp_logits.argmax(-1), test_targets),
        paper_tacs_context_vs_same_weights_nc=mcnemar_stats(pp_nc_logits.argmax(-1), pp_logits.argmax(-1), test_targets),
    )

    print("\n=== OXFORD-IIIT PETS OFFICIAL TEST SET (3,669 images, 37 classes) ===", flush=True)
    for r in rows:
        extra = f" | uniq={r['unique_contexts']:3d}/{len(pool_targets)} | same_cls={r['same_class_rate_pct']:5.2f}%" if "unique_contexts" in r else ""
        print(f"{r['method']:<52} | Acc={r['accuracy_pct']:6.2f}% ({r['correct']:4d}/{r['total']}) | mAcc={r['macc_pct']:6.2f}% | CE={r['mean_ce']:.4f}{extra}", flush=True)

    print("\n=== PAIRED MCNEMAR COMPARISONS (3,669 test images) ===", flush=True)
    for k, v in comparisons.items():
        print(f"{k:<42} | +{v['b_helped']} / -{v['b_hurt']} (net {v['net_images']:+d}) | p={v['p_value']:.6f}", flush=True)

    payload = dict(
        dataset="oxford_iiit_pets",
        split_role="official_test",
        num_queries=len(test_targets),
        pool_size=len(pool_targets),
        test_evaluated=True,
        weights_updated=False,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        v2_learned_weights=dict(frozen_prior_weight=round(fw, 4), selector_logit_scale=round(ls, 4)),
        checkpoints=dict(
            no_context_sha256=digest(nc_ckpt),
            reference_encoder_sha256=digest(enc_ckpt),
            two_stage_sha256=digest(ts_ckpt),
            paper_tacs_sha256=digest(paper_ckpt),
            two_stage_v2_sha256=digest(v2_ckpt),
        ),
        results=rows,
        mcnemar_comparisons=comparisons,
    )
    atomic_json(args.output, payload)
    print(f"\nSaved report to {args.output} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
