"""Oxford-IIIT Pets 4-model benchmark trainer (No-context, Two-Stage, Paper TACS, Two-Stage v2)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ..baselines import BaselineModel
from ..caltech.data import atomic_json, digest
from ..caltech.improved import scheduled_policy_weight, scheduled_temperature
from ..caltech.improved_v2 import (
    ModelEMA,
    build_llrd_optimizer_and_scheduler,
    evaluate_improved_v2,
    train_improved_v2_epoch,
)
from ..caltech.paper_tacs import evaluate_paper_tacs, preload_pool_tensors, train_paper_tacs_epoch
from ..caltech.run import require_manifest, source_digest
from ..device import seed_everything
from ..losses import TACSLoss
from ..model import TACSModel, create_task_network, create_vision_encoder
from ..retrieval import CosineSimilarityRetriever, TopKContextDataset, precompute_candidate_embeddings
from ..train import _atomic_torch_save, build_optimizer_and_scheduler, evaluate, train_one_epoch
from .data import NUM_CLASSES, PROTOCOL, datasets, prepare


@dataclass
class PetsConfig:
    baseline: str
    dataset: str = "oxford_iiit_pets"
    backbone: str = "dinov3_vits16"
    task_network_version: str = "role_v2"
    num_classes: int = NUM_CLASSES
    embedding_dim: int = 384
    image_size: int = 256
    seed: int = 44
    epochs: int = 50
    batch_size: int = 8
    gradient_accumulation_steps: int = 8
    advantage_scope: str = "microbatch"
    lr: float = 1e-4
    selector_lr: float = 5e-5
    head_lr: float = 3e-4
    llrd_decay: float = 0.75
    min_lr: float = 0.0
    warmup_epochs: int = 5
    weight_decay: float = 1e-4
    ema_decay: float = 0.99
    selector_temperature: float = 0.1
    temperature_start: float = 0.5
    policy_weight: float = 1.0
    policy_warmup_epochs: int = 5
    topk_candidates: int = 32
    num_workers: int = 0
    amp: bool = True
    aux_query_weight: float = 0.0
    entropy_weight: float = 0.0
    label_smoothing: float = 0.0
    rloo_samples: int = 2
    live_candidate_grad: bool = True
    selector_scoring_mode: str = "dot"
    init_logit_scale: float = 10.0
    use_residual_prior: bool = False
    init_frozen_weight: float = 5.0
    vertical_flip: bool = False

    def __post_init__(self):
        if self.baseline not in ("no_context", "two_stage", "tacs_paper", "two_stage_v2"):
            raise ValueError(f"Unsupported Pets baseline: {self.baseline}")
        if self.batch_size * self.gradient_accumulation_steps != 64:
            raise ValueError("Effective batch size must be 64")
        if self.epochs < 1 or not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("Invalid epochs/warmup")


def make_config(baseline: str, epochs: int = 50, seed: int = 44) -> PetsConfig:
    warmup = min(5, max(0, epochs - 1))
    if baseline == "no_context":
        return PetsConfig(
            baseline="no_context",
            seed=seed,
            epochs=epochs,
            warmup_epochs=warmup,
            batch_size=8,
            gradient_accumulation_steps=8,
            topk_candidates=0,
        )
    if baseline == "two_stage":
        return PetsConfig(
            baseline="two_stage",
            seed=seed,
            epochs=epochs,
            warmup_epochs=warmup,
            batch_size=4,
            gradient_accumulation_steps=16,
            advantage_scope="microbatch",
            policy_weight=1.0,
            selector_temperature=0.1,
            topk_candidates=32,
            selector_scoring_mode="dot",
            aux_query_weight=0.0,
        )
    if baseline == "tacs_paper":
        return PetsConfig(
            baseline="tacs_paper",
            seed=seed,
            epochs=epochs,
            warmup_epochs=warmup,
            batch_size=8,
            gradient_accumulation_steps=8,
            advantage_scope="effective_batch",
            policy_weight=1.0,
            selector_temperature=0.1,
            topk_candidates=0,
            selector_scoring_mode="dot",
            aux_query_weight=0.0,
            vertical_flip=True,
            live_candidate_grad=True,
        )
    if baseline == "two_stage_v2":
        return PetsConfig(
            baseline="two_stage_v2",
            seed=seed,
            epochs=epochs,
            warmup_epochs=warmup,
            batch_size=8,
            gradient_accumulation_steps=8,
            advantage_scope="rloo",
            lr=1e-4,
            selector_lr=5e-5,
            head_lr=3e-4,
            llrd_decay=0.75,
            ema_decay=0.99,
            selector_temperature=0.1,
            temperature_start=0.5,
            policy_weight=0.5,
            policy_warmup_epochs=min(8, max(1, epochs // 8)),
            topk_candidates=32,
            aux_query_weight=0.5,
            entropy_weight=0.005,
            label_smoothing=0.0,
            rloo_samples=2,
            live_candidate_grad=True,
            selector_scoring_mode="cosine",
            init_logit_scale=5.0,
            use_residual_prior=True,
            init_frozen_weight=5.0,
            vertical_flip=False,
        )
    raise ValueError(f"Unknown baseline: {baseline}")


def build_model(cfg: PetsConfig, device: torch.device, pretrained: bool = True) -> nn.Module:
    seed_everything(cfg.seed)
    encoder = create_vision_encoder(cfg.backbone, cfg.embedding_dim, pretrained=pretrained)
    task = create_task_network(
        cfg.backbone,
        cfg.num_classes,
        cfg.embedding_dim,
        pretrained=pretrained,
        task_network_version=cfg.task_network_version,
    )
    if cfg.baseline == "no_context":
        model: nn.Module = BaselineModel(cfg.num_classes, cfg.embedding_dim, "no_context", encoder, task)
    else:
        model = TACSModel(
            cfg.num_classes,
            cfg.embedding_dim,
            cfg.selector_temperature,
            True,
            encoder=encoder,
            task_network=task,
            selector_scoring_mode=cfg.selector_scoring_mode,
            init_logit_scale=cfg.init_logit_scale,
            use_residual_prior=cfg.use_residual_prior,
            init_frozen_weight=cfg.init_frozen_weight,
        )
    return model.to(device)


def build_loaders(cfg: PetsConfig, data_root: Path, inventory: dict, split: dict, reference: Path, device: torch.device):
    query, pool, val, _ = datasets(data_root, inventory, split, vertical_flip=cfg.vertical_flip)
    if cfg.baseline in ("two_stage", "two_stage_v2"):
        frozen = create_vision_encoder(cfg.backbone, cfg.embedding_dim, pretrained=False).to(device)
        payload = torch.load(reference, map_location="cpu", weights_only=True)
        if (
            payload["metadata"]["dataset"] != cfg.dataset
            or payload["metadata"]["inventory_sha256"] != inventory["inventory_sha256"]
            or payload["metadata"]["protocol"] != PROTOCOL
        ):
            raise ValueError("Wrong Pets reference encoder")
        frozen.load_state_dict(payload["encoder_state_dict"], strict=True)
        bank = precompute_candidate_embeddings(pool, frozen, 32, device)
        retriever = CosineSimilarityRetriever(bank["embeddings"], bank["indices"], bank["targets"], pool)
        print(f"Preparing fixed top-{cfg.topk_candidates} assignments for Pets train/val...", flush=True)
        if cfg.baseline == "two_stage_v2":
            retrieval_queries = Subset(pool.dataset, query.indices)
            query = TopKContextDataset(
                query, pool, retriever, frozen, device, 32, cfg.topk_candidates,
                retrieval_query_dataset=retrieval_queries,
            )
        else:
            query = TopKContextDataset(query, pool, retriever, frozen, device, 32, cfg.topk_candidates)
        val = TopKContextDataset(val, pool, retriever, frozen, device, 32, cfg.topk_candidates)
        del frozen, bank, payload
    train_loader = DataLoader(query, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    if cfg.baseline in ("tacs_paper", "two_stage_v2"):
        train_loader._pool_dataset = pool
    return train_loader, val_loader


def _restore(path: Path, model, optimizer, scheduler, scaler, cfg: PetsConfig, ema=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("config") != asdict(cfg) or payload.get("epoch", 0) != len(payload.get("history", [])):
        raise ValueError("Checkpoint config/history mismatch")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if ema is not None and payload.get("ema_state_dict") is not None:
        ema.load_state_dict(payload["ema_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    scaler.load_state_dict(payload["scaler_state_dict"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if payload["cuda_rng_state_all"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in payload["cuda_rng_state_all"]])
    random.setstate(payload["python_rng_state"])
    ns = payload["numpy_rng_state"]
    np.random.set_state((ns[0], ns[1].numpy(), ns[2], ns[3], ns[4]))
    return payload["epoch"] + 1, payload["best_val_accuracy"], payload["history"]


def fit(cfg: PetsConfig, model, train_loader, val_loader, output: Path, inventory: dict, device: torch.device, stop_after=None):
    output = Path(output)
    ema = None
    if cfg.baseline == "two_stage_v2":
        optimizer, scheduler = build_llrd_optimizer_and_scheduler(
            model,
            backbone_lr=cfg.lr,
            selector_lr=cfg.selector_lr,
            head_lr=cfg.head_lr,
            llrd_decay=cfg.llrd_decay,
            weight_decay=cfg.weight_decay,
            epochs=cfg.epochs,
            warmup_epochs=cfg.warmup_epochs,
            min_lr=cfg.min_lr,
        )
        ema = ModelEMA(model, decay=cfg.ema_decay)
    else:
        optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)

    amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    compare_no_context = cfg.baseline != "no_context"
    criterion = TACSLoss(cfg.policy_weight, aux_query_weight=cfg.aux_query_weight) if cfg.baseline == "two_stage" else nn.CrossEntropyLoss()

    start, best, history = 1, -1.0, []
    latest = output / "checkpoint_latest.pt"
    if latest.is_file():
        start, best, history = _restore(latest, model, optimizer, scheduler, scaler, cfg, ema=ema)
        print(f"RESUME {cfg.baseline}: next epoch {start}/{cfg.epochs}", flush=True)

    pool_images_cpu = pool_targets_cpu = None
    if cfg.baseline in ("tacs_paper", "two_stage_v2"):
        pool_images_cpu, pool_targets_cpu = preload_pool_tensors(train_loader._pool_dataset)

    end = min(cfg.epochs, stop_after if stop_after is not None else cfg.epochs)
    for epoch in range(start, end + 1):
        began = time.perf_counter()
        print(f"[{cfg.baseline}] Epoch {epoch}/{cfg.epochs} TRAIN START ({len(train_loader)} batches)", flush=True)
        lr = optimizer.param_groups[0]["lr"]
        if cfg.baseline == "two_stage_v2":
            epoch_pw = scheduled_policy_weight(epoch, cfg.policy_weight, cfg.policy_warmup_epochs)
            epoch_tau = scheduled_temperature(epoch, cfg.epochs, cfg.temperature_start, cfg.selector_temperature)
            model.selector.temperature = epoch_tau
            tr = train_improved_v2_epoch(
                model, train_loader, optimizer, device,
                pool_images_cpu=pool_images_cpu,
                ema=ema,
                scaler=scaler, amp_enabled=amp,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                policy_weight=epoch_pw,
                aux_query_weight=cfg.aux_query_weight,
                entropy_weight=cfg.entropy_weight,
                label_smoothing=cfg.label_smoothing,
                rloo_samples=cfg.rloo_samples,
                live_candidate_grad=cfg.live_candidate_grad,
            )
            va = evaluate_improved_v2(
                ema.module, val_loader, device,
                pool_images_cpu=pool_images_cpu,
                pool_targets_cpu=pool_targets_cpu,
                amp_enabled=amp,
            )
        elif cfg.baseline == "tacs_paper":
            tr = train_paper_tacs_epoch(
                model, train_loader, optimizer, device,
                pool_images_cpu=pool_images_cpu,
                scaler=scaler, amp_enabled=amp,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                policy_weight=cfg.policy_weight,
                tau=cfg.selector_temperature,
                live_candidate_grad=cfg.live_candidate_grad,
            )
            va = evaluate_paper_tacs(
                model, val_loader, device,
                pool_images_cpu=pool_images_cpu,
                pool_targets_cpu=pool_targets_cpu,
                amp_enabled=amp,
            )
        else:
            tr = train_one_epoch(
                model, train_loader, optimizer, criterion, device,
                scaler=scaler, amp_enabled=amp,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                advantage_scope=cfg.advantage_scope,
            )
            va = evaluate(
                model, val_loader, criterion, device,
                amp_enabled=amp, compare_no_context=compare_no_context,
            )
        scheduler.step()
        row = dict(
            epoch=epoch, lr=lr, train_acc=tr["accuracy"], train_loss=tr["loss"],
            val_acc=va["accuracy"], val_loss=va["loss"], val_macc=va["accuracy"],
            seconds=time.perf_counter() - began,
        )
        if compare_no_context:
            row.update(
                val_no_context_acc=va["no_context_accuracy"],
                val_context_helped=va["context_helped"],
                val_context_hurt=va["context_hurt"],
            )
        if cfg.baseline == "tacs_paper":
            row.update(
                val_unique_contexts=va["unique_contexts"],
                val_same_class_rate=va["same_class_rate"],
                train_mean_reward=tr["mean_reward"],
            )
        if cfg.baseline == "two_stage_v2":
            row.update(
                policy_weight=round(epoch_pw, 4),
                selector_temperature=round(epoch_tau, 4),
                policy_entropy=tr["policy_entropy"],
                val_unique_contexts=va["unique_contexts"],
                val_same_class_rate=va["same_class_rate"],
                frozen_prior_weight=va["frozen_prior_weight"],
                selector_logit_scale=va["selector_logit_scale"],
            )
        history.append(row)
        if not all(np.isfinite(x) for x in (tr["loss"], va["loss"], va["accuracy"])):
            raise ValueError("Nonfinite training/validation metrics")
        if va["accuracy"] > best:
            best = va["accuracy"]
            best_state = ema.module.state_dict() if ema is not None else model.state_dict()
            _atomic_torch_save(
                dict(
                    epoch=epoch, config=asdict(cfg), classes=inventory["classes"],
                    model_state_dict=best_state, val_accuracy=best, protocol=PROTOCOL,
                ),
                output / "checkpoint_best.pt",
            )
            if cfg.baseline == "no_context":
                _atomic_torch_save(
                    dict(
                        encoder_state_dict=model.encoder.state_dict(),
                        metadata=dict(
                            dataset=cfg.dataset,
                            protocol=PROTOCOL,
                            inventory_sha256=inventory["inventory_sha256"],
                            origin="frozen DINOv3 retriever stored with Pets No-context run",
                        ),
                    ),
                    output / "best_encoder.pt",
                )
        ns = np.random.get_state()
        extra_latest = dict(ema_state_dict=ema.state_dict()) if ema is not None else {}
        _atomic_torch_save(
            dict(
                epoch=epoch, config=asdict(cfg), history=history, best_val_accuracy=best,
                model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                torch_rng_state=torch.get_rng_state(),
                cuda_rng_state_all=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                python_rng_state=random.getstate(),
                numpy_rng_state=(ns[0], torch.from_numpy(ns[1].copy()), ns[2], ns[3], ns[4]),
                **extra_latest,
            ),
            latest,
        )
        atomic_json(
            output / "metrics.json",
            dict(
                config=asdict(cfg), history=history, best_val_acc=best,
                classes=inventory["classes"], protocol=PROTOCOL, test_result=None,
            ),
        )
        print(
            f"[{cfg.baseline}] epoch {epoch}/{cfg.epochs} | train={tr['accuracy']:.2%} | "
            f"val={va['accuracy']:.2%} (best={best:.2%}) | {row['seconds']:.1f}s",
            flush=True,
        )

    if len(history) == cfg.epochs:
        report = dict(
            status="complete",
            config=asdict(cfg),
            protocol=PROTOCOL,
            test_evaluated=False,
            best_val_accuracy=best,
            checkpoint_sha256=digest(output / "checkpoint_best.pt"),
            metrics_sha256=digest(output / "metrics.json"),
            reference_encoder_sha256=digest(output / "best_encoder.pt") if cfg.baseline == "no_context" else None,
        )
        atomic_json(output / "result.json", report)
        print(f"COMPLETE {cfg.baseline}: best_val={best:.2%}", flush=True)
        return report
    return dict(status="partial", last_epoch=len(history))


def run_one(data_root: Path, output_root: Path, baseline: str, epochs: int = 50, seed: int = 44, stop_after=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    cfg = make_config(baseline, epochs=epochs, seed=seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    output_root = Path(output_root)
    inventory, split = prepare(data_root, output_root / "split.json", download=False)
    reference = output_root / "no_context/best_encoder.pt"
    needs_ref = baseline in ("two_stage", "two_stage_v2")
    if needs_ref:
        ctrl = json.loads((output_root / "no_context/result.json").read_text(encoding="utf-8"))
        if ctrl.get("status") != "complete" or digest(reference) != ctrl["reference_encoder_sha256"]:
            raise ValueError("Complete Pets no_context first")
    output = output_root / baseline
    manifest = dict(
        kind="oxford_iiit_pets_bench",
        protocol=PROTOCOL,
        config=asdict(cfg),
        source_sha256=source_digest(),
        inventory_sha256=inventory["inventory_sha256"],
        split_sha256=digest(output_root / "split.json"),
        reference_sha256=digest(reference) if needs_ref else None,
        environment=dict(
            torch=str(torch.__version__),
            torchvision=version("torchvision"),
            timm=version("timm"),
            numpy=version("numpy"),
            gpu=torch.cuda.get_device_name(0),
        ),
        test_evaluated=False,
    )
    require_manifest(output, manifest)
    if (output / "result.json").is_file():
        res = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if res.get("status") == "complete" and res.get("config") == asdict(cfg):
            print("ALREADY COMPLETE", baseline, res["best_val_accuracy"], flush=True)
            return res
    seed_everything(cfg.seed)
    device = torch.device("cuda")
    loaders = build_loaders(cfg, data_root, inventory, split, reference, device)
    model = build_model(cfg, device, pretrained=True)
    return fit(cfg, model, *loaders, output, inventory, device, stop_after=stop_after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/pets_bench/seed44_ep50_v1"))
    parser.add_argument(
        "--baseline",
        choices=["no_context", "two_stage", "tacs_paper", "two_stage_v2", "all4"],
        default="all4",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--stop-after", type=int, default=None)
    args = parser.parse_args()

    inventory, split = prepare(args.data_root, args.output_root / "split.json", download=True)
    print(
        f"PETS DATA: {len(inventory['classes'])} classes | "
        f"query_train={len(split['query_train'])}, pool={len(split['candidate_pool'])}, "
        f"val={len(split['validation'])}, official_test={len(inventory['test_items'])}",
        flush=True,
    )
    order = ("no_context", "two_stage", "tacs_paper", "two_stage_v2") if args.baseline == "all4" else (args.baseline,)
    for name in order:
        print(f"\n=== RUN PETS {name} ({args.epochs} epochs) ===", flush=True)
        res = run_one(args.data_root, args.output_root, name, epochs=args.epochs, seed=args.seed, stop_after=args.stop_after)
        if res.get("status") != "complete":
            break
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
