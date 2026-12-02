"""Verified real-checkpoint inference engine with full 5-step trace for Two-Stage Improved v2."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any, Callable

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from ..baselines import BaselineModel
from ..caltech.data import CaltechImages, transforms
from ..device import resolve_device
from ..model import TACSModel, create_task_network, create_vision_encoder
from ..pets.data import PetsImages
from ..train import _autocast_context
from .artifacts import DATASETS, ROOT, load_benchmark_summary, verify_dataset_artifacts

MAX_EXTERNAL_PIXELS = 16_000_000
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _encode_bank(
    encoder: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    batch_size: int,
    amp: bool,
    normalize: bool,
) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with _autocast_context(device, amp):
                emb = encoder(images)
            emb = emb.float()
            if normalize:
                emb = F.normalize(emb, dim=-1)
            chunks.append(emb.cpu())
    return torch.cat(chunks, dim=0)


def _normalize_grid_01(grid: torch.Tensor) -> tuple[list[list[float]], list[float]]:
    flat = grid.float()
    lo = float(flat.min().item())
    hi = float(flat.max().item())
    span = hi - lo
    if span < 1e-6:
        norm = torch.full_like(flat, 0.5)
    else:
        norm = (flat - lo) / span
    return [[round(float(v), 4) for v in row] for row in norm.tolist()], [round(lo, 4), round(hi, 4)]


def _topk_predictions(logits: torch.Tensor, classes: list[str], k: int = 5) -> list[dict[str, Any]]:
    probs, idxs = logits.float().softmax(dim=-1).topk(min(k, len(classes)), dim=-1)
    return [
        {"label": classes[int(i)], "class_index": int(i), "probability": round(float(p), 6)}
        for i, p in zip(idxs[0].tolist(), probs[0].tolist())
    ]


def load_external_image(raw_bytes: bytes, filename: str, dataset_key: str) -> tuple[Image.Image, dict[str, Any]]:
    """Validate and decode an uploaded custom image safely (RGB, <=16MP, no ground truth)."""
    if dataset_key not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_key}")
    spec = DATASETS[dataset_key]
    with Image.open(io.BytesIO(raw_bytes)) as src:
        if src.width * src.height > MAX_EXTERNAL_PIXELS:
            raise ValueError("Ảnh quá lớn: giới hạn tối đa 16 megapixel.")
        image = ImageOps.exif_transpose(src).convert("RGB")
    return image, {
        "kind": "external",
        "dataset": dataset_key,
        "split": "external",
        "position": None,
        "dataset_index": None,
        "filename": Path(filename).name or "uploaded_image.jpg",
        "target": None,
        "target_index": None,
        "original_size": [image.width, image.height],
        "warning": (
            f"Ảnh tải lên ngoài tập dữ liệu (không có nhãn thật). Mô hình đóng (closed-set) bắt buộc "
            f"chọn 1 trong {spec.num_classes} lớp của {spec.title} và không tự chấm ĐÚNG/SAI."
        ),
    }


def _summarize_v2_outcome(
    query: dict[str, Any],
    v2_row: dict[str, Any],
    v2_nc_row: dict[str, Any],
    nc_row: dict[str, Any],
    ts_row: dict[str, Any],
    pp_row: dict[str, Any],
    reranked: bool,
    stage1_rank: int,
) -> tuple[str, str]:
    target = query.get("target")
    v2_pred = v2_row["prediction"]
    v2_prob = v2_row["confidence"] * 100.0
    ctx_lbl = v2_row.get("context_label") or "?"
    rank_txt = f"đảo từ GĐ1 #{stage1_rank} lên #1" if reranked else "giữ nguyên GĐ1 #1"

    if target is None:
        return (
            "warn",
            f'Ảnh riêng (không có nhãn thật): v2 {rank_txt} để chọn context "{ctx_lbl}", '
            f'dự đoán "{v2_pred}" ({v2_prob:.1f}%). '
            f'Bỏ context cùng weights đoán "{v2_nc_row["prediction"]}" ({v2_nc_row["confidence"]*100:.1f}%). '
            f'Không tự chấm ĐÚNG/SAI.',
        )

    ok_v2 = bool(v2_row.get("correct"))
    ok_v2_nc = bool(v2_nc_row.get("correct"))
    ok_nc = bool(nc_row.get("correct"))
    ok_ts = bool(ts_row.get("correct"))
    ok_pp = bool(pp_row.get("correct"))

    failed_baselines = []
    if not ok_nc:
        failed_baselines.append(f'No-context ("{nc_row["prediction"]}")')
    if not ok_ts:
        failed_baselines.append(f'Two-Stage gốc ("{ts_row["prediction"]}")')
    if not ok_pp:
        failed_baselines.append(f'TACS bài báo ("{pp_row["prediction"]}")')

    if ok_v2 and not ok_v2_nc:
        extra = f' Đồng thời vượt qua {", ".join(failed_baselines)}.' if failed_baselines else ""
        return (
            "help",
            f'CONTEXT GIÚP CỨU DỰ ĐOÁN (cùng weights v2): GĐ2 {rank_txt} chọn ảnh "{ctx_lbl}" '
            f'giúp v2 đoán ĐÚNG "{v2_pred}" ({v2_prob:.1f}%), trong khi bỏ context cùng weights '
            f'đoán SAI "{v2_nc_row["prediction"]}" ({v2_nc_row["confidence"]*100:.1f}%).{extra}',
        )
    if ok_v2 and failed_baselines:
        return (
            "help",
            f'TWO-STAGE IMPROVED V2 VƯỢT TRỘI: GĐ2 {rank_txt} chọn context "{ctx_lbl}" và đoán ĐÚNG '
            f'"{v2_pred}" ({v2_prob:.1f}%), trong khi {", ".join(failed_baselines)} đoán SAI.',
        )
    if (not ok_v2) and ok_v2_nc:
        return (
            "hurt",
            f'TRƯỜNG HỢP TRUNG THỰC — CONTEXT GÂY NHIỄU: v2 chọn ảnh "{ctx_lbl}" ({rank_txt}) khiến '
            f'dự đoán SAI "{v2_pred}" ({v2_prob:.1f}%), còn bỏ context cùng weights đoán ĐÚNG '
            f'"{v2_nc_row["prediction"]}" ({v2_nc_row["confidence"]*100:.1f}%). Nhãn thật: "{target}".',
        )
    if ok_v2:
        delta = (v2_row["confidence"] - v2_nc_row["confidence"]) * 100.0
        sign = "+" if delta >= 0 else ""
        return (
            "ok",
            f'DỰ ĐOÁN ĐÚNG "{v2_pred}" ({v2_prob:.1f}%): GĐ2 {rank_txt} chọn ảnh "{ctx_lbl}". '
            f'Bỏ context cùng weights cũng đoán ĐÚNG ({v2_nc_row["confidence"]*100:.1f}%, chênh {sign}{delta:.1f} điểm %).',
        )
    return (
        "hurt",
        f'CÙNG SAI (nhãn thật: "{target}"): v2 chọn "{ctx_lbl}" ({rank_txt}) đoán "{v2_pred}" ({v2_prob:.1f}%), '
        f'bỏ context đoán "{v2_nc_row["prediction"]}" ({v2_nc_row["confidence"]*100:.1f}%).',
    )


def _default_progress(msg: str) -> None:
    print(msg, flush=True)


class V2DemoEngine:
    """Verified real-checkpoint multi-model inference engine for the v2 step-by-step demo."""

    def __init__(
        self,
        dataset_key: str,
        *,
        root: Path = ROOT,
        data_root: Path | None = None,
        cache_dir: Path | None = None,
        device: str = "auto",
        progress: Callable[[str], None] = _default_progress,
    ) -> None:
        started = time.perf_counter()
        if dataset_key not in DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_key}")
        self.dataset_key = dataset_key
        self.spec = DATASETS[dataset_key]
        self.root = Path(root)
        self.data_root = Path(data_root) if data_root is not None else self.root / "data"
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.root / "artifacts/demo_cache/v2_demo"

        progress(f"[{self.spec.title}] Đang xác minh SHA-256 của 5 file checkpoint thật & split…")
        verified = verify_dataset_artifacts(dataset_key, root=self.root)
        self.verified = verified
        self.benchmark_summary = load_benchmark_summary(dataset_key, root=self.root)

        self.device = resolve_device(device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.amp = self.device.type == "cuda"
        self.transform = transforms(train=False)

        # Load real RGB image datasets (pool, validation, test)
        inventory = json.loads(verified["inventory_path"].read_text(encoding="utf-8"))
        split = json.loads(verified["split_path"].read_text(encoding="utf-8"))
        self.classes: list[str] = list(inventory["classes"])
        self.num_classes = len(self.classes)
        self.split = split

        if dataset_key == "caltech101":
            self.full_dataset = CaltechImages(self.data_root, inventory, self.transform)
            self.pool_indices: list[int] = list(split["candidate_pool"])
            self.val_indices: list[int] = list(split["validation"])
            self.test_indices: list[int] = list(split["test"])
            self.pool_ds: Any = Subset(self.full_dataset, self.pool_indices)
            self.val_ds: Any = Subset(self.full_dataset, self.val_indices)
            self.test_ds: Any = Subset(self.full_dataset, self.test_indices)
            self._pool_targets = [int(self.full_dataset.targets[i]) for i in self.pool_indices]
            self._val_targets = [int(self.full_dataset.targets[i]) for i in self.val_indices]
            self._test_targets = [int(self.full_dataset.targets[i]) for i in self.test_indices]
            self._inventory_items = inventory["items"]
        else:
            self.trainval_ds = PetsImages(self.data_root, inventory["trainval_items"], self.classes, self.transform)
            self.test_full_ds = PetsImages(self.data_root, inventory["test_items"], self.classes, self.transform)
            self.pool_indices = list(split["candidate_pool"])
            self.val_indices = list(split["validation"])
            self.test_indices = list(range(len(inventory["test_items"])))
            self.pool_ds = Subset(self.trainval_ds, self.pool_indices)
            self.val_ds = Subset(self.trainval_ds, self.val_indices)
            self.test_ds = self.test_full_ds
            self._pool_targets = [int(self.trainval_ds.targets[i]) for i in self.pool_indices]
            self._val_targets = [int(self.trainval_ds.targets[i]) for i in self.val_indices]
            self._test_targets = [int(self.test_full_ds.targets[i]) for i in self.test_indices]
            self._trainval_items = inventory["trainval_items"]
            self._test_items = inventory["test_items"]

        # Load verified checkpoints (eval only, weights frozen)
        ckpts = verified["checkpoints"]
        progress(f"[{self.spec.title}] Nạp Frozen DINOv3 Encoder + 4 mô hình so sánh lên {self.device}…")

        self.frozen_encoder = create_vision_encoder("dinov3_vits16", 384, pretrained=False)
        enc_payload = torch.load(ckpts["reference_encoder"]["path"], map_location="cpu", weights_only=True)
        self.frozen_encoder.load_state_dict(enc_payload["encoder_state_dict"], strict=True)
        self.frozen_encoder.to(self.device).eval()
        del enc_payload

        # 1. Two-Stage Improved v2 (EMA checkpoint)
        self.v2_model = TACSModel(
            self.num_classes,
            384,
            0.1,
            True,
            encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
            task_network=create_task_network("dinov3_vits16", self.num_classes, 384, pretrained=False, task_network_version="role_v2"),
            selector_scoring_mode="cosine",
            init_logit_scale=5.0,
            use_residual_prior=True,
            init_frozen_weight=5.0,
        )
        v2_payload = torch.load(ckpts["two_stage_v2"]["path"], map_location="cpu", weights_only=True)
        self.v2_model.load_state_dict(v2_payload["model_state_dict"], strict=True)
        self.v2_model.to(self.device).eval()
        self.v2_meta = dict(epoch=v2_payload.get("epoch"), val_accuracy=v2_payload.get("val_accuracy"))
        del v2_payload

        # 2. Independent No-context baseline
        self.nc_model = BaselineModel(
            self.num_classes,
            384,
            "no_context",
            encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
            task_network=create_task_network("dinov3_vits16", self.num_classes, 384, pretrained=False, task_network_version="role_v2"),
        )
        nc_payload = torch.load(ckpts["no_context"]["path"], map_location="cpu", weights_only=True)
        self.nc_model.load_state_dict(nc_payload["model_state_dict"], strict=True)
        self.nc_model.to(self.device).eval()
        self.nc_meta = dict(epoch=nc_payload.get("epoch"), val_accuracy=nc_payload.get("val_accuracy"))
        del nc_payload

        # 3. Original Two-Stage baseline (dot top-1)
        self.ts_model = TACSModel(
            self.num_classes,
            384,
            0.1,
            True,
            encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
            task_network=create_task_network("dinov3_vits16", self.num_classes, 384, pretrained=False, task_network_version="role_v2"),
            selector_scoring_mode="dot",
        )
        ts_payload = torch.load(ckpts["two_stage"]["path"], map_location="cpu", weights_only=True)
        self.ts_model.load_state_dict(ts_payload["model_state_dict"], strict=True)
        self.ts_model.to(self.device).eval()
        self.ts_meta = dict(epoch=ts_payload.get("epoch"), val_accuracy=ts_payload.get("val_accuracy"))
        del ts_payload

        # 4. Faithful Paper TACS (full pool dot)
        self.paper_model = TACSModel(
            self.num_classes,
            384,
            0.1,
            True,
            encoder=create_vision_encoder("dinov3_vits16", 384, pretrained=False),
            task_network=create_task_network("dinov3_vits16", self.num_classes, 384, pretrained=False, task_network_version="role_v2"),
            selector_scoring_mode="dot",
        )
        pp_payload = torch.load(ckpts["tacs_paper"]["path"], map_location="cpu", weights_only=True)
        self.paper_model.load_state_dict(pp_payload["model_state_dict"], strict=True)
        self.paper_model.to(self.device).eval()
        self.pp_meta = dict(epoch=pp_payload.get("epoch"), val_accuracy=pp_payload.get("val_accuracy"))
        del pp_payload

        # Learned v2 residual parameters
        self.w_frozen = float(self.v2_model.selector.frozen_prior_weight.clamp(0.0, 50.0).item())
        self.logit_scale = float(self.v2_model.selector.logit_scale.exp().clamp(1.0, 100.0).item())
        role_emb = self.v2_model.task_network.context_role_embedding
        self.context_role_norm = float(role_emb.float().norm().item()) if role_emb is not None else 0.0

        # Build / load verified pool embedding cache
        identity = {
            "schema": 1,
            "dataset": dataset_key,
            "split_sha256": verified["split_sha256"],
            "inventory_sha256": verified["inventory_sha256"],
            "checkpoints": {k: v["sha256"] for k, v in ckpts.items()},
            "device": str(self.device),
            "amp": self.amp,
            "torch": str(torch.__version__),
            "transform": "RGB/Resize256x256/ImageNetNorm",
        }
        cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
        cache_path = self.cache_dir / f"{dataset_key}_{cache_key}.pt"
        bank_bs = 32 if self.device.type == "cuda" else 8

        if cache_path.is_file():
            progress(f"[{self.spec.title}] Nạp kho đặc trưng {len(self.pool_ds)} ảnh pool từ cache đã xác minh…")
            saved = torch.load(cache_path, map_location="cpu", weights_only=True)
            if saved.get("identity") != identity:
                raise ValueError("V2 demo embedding cache identity mismatch")
            pool_frz = saved["pool_frz"]
            pool_v2 = saved["pool_v2"]
            pool_ts = saved["pool_ts"]
            pool_pp = saved["pool_pp"]
        else:
            progress(f"[{self.spec.title}] Trích xuất kho đặc trưng {len(self.pool_ds)} ảnh pool (chỉ chạy lần đầu)…")
            pool_frz = _encode_bank(self.frozen_encoder, self.pool_ds, self.device, bank_bs, False, normalize=True)
            pool_v2 = _encode_bank(self.v2_model.selector.encoder, self.pool_ds, self.device, bank_bs, self.amp, normalize=True)
            pool_ts = _encode_bank(self.ts_model.selector.encoder, self.pool_ds, self.device, bank_bs, self.amp, normalize=False)
            pool_pp = _encode_bank(self.paper_model.selector.encoder, self.pool_ds, self.device, bank_bs, self.amp, normalize=False)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            torch.save(
                dict(identity=identity, pool_frz=pool_frz, pool_v2=pool_v2, pool_ts=pool_ts, pool_pp=pool_pp),
                tmp,
            )
            tmp.replace(cache_path)

        expected = (len(self.pool_ds), 384)
        for name, bank in (("pool_frz", pool_frz), ("pool_v2", pool_v2), ("pool_ts", pool_ts), ("pool_pp", pool_pp)):
            if tuple(bank.shape) != expected or not bool(torch.isfinite(bank).all()):
                raise ValueError(f"Invalid embedding bank: {name}")

        self.pool_frz = pool_frz.to(self.device)
        self.pool_v2 = pool_v2.to(self.device)
        self.pool_ts = pool_ts.to(self.device)
        self.pool_pp = pool_pp.to(self.device)
        self.pool_pp_norms = self.pool_pp.float().norm(dim=-1).cpu()

        self.setup_seconds = round(time.perf_counter() - started, 2)
        self.metadata = {
            "dataset": dataset_key,
            "dataset_title": self.spec.title,
            "num_classes": self.num_classes,
            "pool_size": len(self.pool_ds),
            "validation_size": len(self.val_ds),
            "test_size": len(self.test_ds),
            "topk_candidates": 32,
            "device": str(self.device),
            "amp": self.amp,
            "weights_updated": False,
            "torch_version": str(torch.__version__),
            "setup_seconds": self.setup_seconds,
            "learned_frozen_weight": round(self.w_frozen, 4),
            "learned_logit_scale": round(self.logit_scale, 4),
            "context_role_norm": round(self.context_role_norm, 4),
            "split_sha256": verified["split_sha256"],
            "inventory_sha256": verified["inventory_sha256"],
            "checkpoints": {
                "two_stage_v2": {"sha256": ckpts["two_stage_v2"]["sha256"], **self.v2_meta},
                "no_context": {"sha256": ckpts["no_context"]["sha256"], **self.nc_meta},
                "two_stage": {"sha256": ckpts["two_stage"]["sha256"], **self.ts_meta},
                "tacs_paper": {"sha256": ckpts["tacs_paper"]["sha256"], **self.pp_meta},
                "reference_encoder": {"sha256": ckpts["reference_encoder"]["sha256"]},
            },
        }
        progress(
            f"[{self.spec.title}] Sẵn sàng trong {self.setup_seconds:.1f}s "
            f"(pool={len(self.pool_ds)}, w_frozen={self.w_frozen:.2f}, scale={self.logit_scale:.2f})."
        )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def raw_pool_image(self, pool_position: int) -> Image.Image:
        if not 0 <= pool_position < len(self.pool_indices):
            raise ValueError(f"pool_position out of range: {pool_position}")
        idx = self.pool_indices[pool_position]
        if self.dataset_key == "caltech101":
            return self.full_dataset.raw_image(idx)
        return self.trainval_ds.raw_image(idx)

    def split_image(self, split_name: str, position: int) -> tuple[Image.Image, dict[str, Any]]:
        if split_name == "validation":
            if not 0 <= position < len(self.val_indices):
                raise ValueError(f"Validation position must be in 0..{len(self.val_indices) - 1}")
            idx = self.val_indices[position]
            target_idx = self._val_targets[position]
            if self.dataset_key == "caltech101":
                img = self.full_dataset.raw_image(idx)
                rel = self._inventory_items[idx]["file"]
            else:
                img = self.trainval_ds.raw_image(idx)
                rel = self._trainval_items[idx]["file"]
        elif split_name == "test":
            if not 0 <= position < len(self.test_indices):
                raise ValueError(f"Test position must be in 0..{len(self.test_indices) - 1}")
            idx = self.test_indices[position]
            target_idx = self._test_targets[position]
            if self.dataset_key == "caltech101":
                img = self.full_dataset.raw_image(idx)
                rel = self._inventory_items[idx]["file"]
            else:
                img = self.test_full_ds.raw_image(idx)
                rel = self._test_items[idx]["file"]
        else:
            raise ValueError(f"Unsupported split: {split_name}")

        return img, {
            "kind": split_name,
            "dataset": self.dataset_key,
            "split": split_name,
            "position": int(position),
            "dataset_index": int(idx),
            "filename": rel,
            "target": self.classes[target_idx],
            "target_index": int(target_idx),
            "original_size": [img.width, img.height],
            "warning": None,
        }

    def list_split_items(self, split_name: str = "validation", class_filter: str | None = None, limit: int = 505) -> list[dict[str, Any]]:
        if split_name == "validation":
            targets = self._val_targets
            indices = self.val_indices
        elif split_name == "test":
            targets = self._test_targets
            indices = self.test_indices
        else:
            raise ValueError(f"Unsupported split: {split_name}")
        items = []
        cf = (class_filter or "").strip().lower()
        for pos, (ds_idx, tgt) in enumerate(zip(indices, targets)):
            label = self.classes[tgt]
            if cf and cf not in label.lower():
                continue
            items.append({"position": pos, "dataset_index": int(ds_idx), "label": label})
            if len(items) >= limit:
                break
        return items

    @torch.no_grad()
    def predict(self, image: Image.Image, query_meta: dict[str, Any]) -> dict[str, Any]:
        """Run full 5-step verified inference trace on a single RGB query image."""
        rgb = image.convert("RGB")
        rgb_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        query_info = {**query_meta, "rgb_sha256": rgb_hash, "original_size": [rgb.width, rgb.height]}
        target_label = query_info.get("target")

        query_tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        k_top = min(32, len(self.pool_ds))

        # ------------------------------------------------------------------
        # STEP 2: STAGE 1 — Frozen DINOv3 Coarse Retrieval (Pool -> Top-32)
        # ------------------------------------------------------------------
        self._sync()
        t_s1 = time.perf_counter()
        q_frz = F.normalize(self.frozen_encoder(query_tensor).float(), dim=-1)
        if not bool(torch.isfinite(q_frz).all()) or float(q_frz.norm().item()) == 0.0:
            raise ValueError("Non-finite frozen query embedding")
        all_frz_cos = (q_frz @ self.pool_frz.float().T)[0]  # [N_pool]
        topk_vals, topk_idx = all_frz_cos.topk(k_top, dim=-1)
        self._sync()
        stage1_ms = 1000.0 * (time.perf_counter() - t_s1)

        # ------------------------------------------------------------------
        # STEP 3: STAGE 2 — Two-Stage Improved v2 Residual Cosine Reranking
        # ------------------------------------------------------------------
        self._sync()
        t_s2 = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            q_v2_raw = self.v2_model.selector.encoder(query_tensor)
        q_v2 = F.normalize(q_v2_raw.float(), dim=-1)
        if not bool(torch.isfinite(q_v2).all()):
            raise ValueError("Non-finite v2 selector query embedding")
        cand_v2 = self.pool_v2[topk_idx].float()  # already L2-normalized [K, 384]
        sel_cos = (cand_v2 @ q_v2[0])  # [K]
        frozen_cos = topk_vals.float()  # [K]
        frozen_contrib = self.w_frozen * frozen_cos
        selector_contrib = self.logit_scale * sel_cos
        v2_fused = frozen_contrib + selector_contrib
        v2_probs = F.softmax(v2_fused, dim=-1)
        v2_local = int(v2_fused.argmax(dim=-1).item())
        v2_pool_pos = int(topk_idx[v2_local].item())
        self._sync()
        stage2_ms = 1000.0 * (time.perf_counter() - t_s2)

        # Contrast selectors on the same query (Two-Stage orig + Paper TACS)
        self._sync()
        t_base = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            q_ts = self.ts_model.selector.encoder(query_tensor).float()[0]
            q_pp = self.paper_model.selector.encoder(query_tensor).float()[0]
        ts_cand_embs = self.pool_ts[topk_idx].float()
        ts_dots = ts_cand_embs @ q_ts
        ts_norms = ts_cand_embs.norm(dim=-1)
        ts_local = int(ts_dots.argmax(dim=-1).item())
        ts_pool_pos = int(topk_idx[ts_local].item())

        pp_all_dots = self.pool_pp.float() @ q_pp
        pp_pool_pos = int(pp_all_dots.argmax(dim=-1).item())
        pp_best_dot = float(pp_all_dots[pp_pool_pos].item())
        pp_best_norm = float(self.pool_pp_norms[pp_pool_pos].item())
        pp_norm_pct = float((self.pool_pp_norms <= pp_best_norm).float().mean().item())
        self._sync()
        contrast_sel_ms = 1000.0 * (time.perf_counter() - t_base)

        # ------------------------------------------------------------------
        # STEP 4: STAGE 3 — Patch-Token Fusion (role_v2 + EMA) + Patch Alignment
        # ------------------------------------------------------------------
        v2_ctx_tensor = self.pool_ds[v2_pool_pos][0].unsqueeze(0).to(self.device)
        self._sync()
        t_s3 = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            v2_tokens = self.v2_model.task_network._forward_tokens(query_tensor, v2_ctx_tensor, None, None)
            bb = self.v2_model.task_network.backbone
            v2_logits = self.v2_model.task_network.head(bb.head_drop(bb.fc_norm(v2_tokens[:, 0])))
        if not bool(torch.isfinite(v2_logits).all()):
            raise ValueError("Non-finite v2 logits")
        self._sync()
        stage3_v2_ms = 1000.0 * (time.perf_counter() - t_s3)

        # Compute genuine 16x16 patch-to-[CLS] cosine alignment from final transformer block output
        total_tok = int(v2_tokens.shape[1])
        n_prefix = total_tok - 512
        cls_vec = F.normalize(v2_tokens[0, 0].float(), dim=-1)
        q_patch_vecs = F.normalize(v2_tokens[0, n_prefix : n_prefix + 256].float(), dim=-1)
        c_patch_vecs = F.normalize(v2_tokens[0, n_prefix + 256 : n_prefix + 512].float(), dim=-1)
        q_grid, q_range = _normalize_grid_01((q_patch_vecs @ cls_vec).view(16, 16))
        c_grid, c_range = _normalize_grid_01((c_patch_vecs @ cls_vec).view(16, 16))

        # Controlled ablation: same v2 EMA weights WITHOUT context
        self._sync()
        t_nc_same = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            v2_nc_logits = self.v2_model.task_network(query_tensor, None)
        self._sync()
        stage3_v2_nc_ms = 1000.0 * (time.perf_counter() - t_nc_same)

        # Also check Stage-1 Top-1 on same v2 weights when Stage-2 reranked
        frz1_pool_pos = int(topk_idx[0].item())
        if v2_local != 0:
            frz1_ctx_tensor = self.pool_ds[frz1_pool_pos][0].unsqueeze(0).to(self.device)
            with _autocast_context(self.device, self.amp):
                v2_frz1_logits = self.v2_model.task_network(query_tensor, frz1_ctx_tensor)
        else:
            v2_frz1_logits = v2_logits

        # ------------------------------------------------------------------
        # STEP 5: Live inference on all 3 independent comparison checkpoints
        # ------------------------------------------------------------------
        self._sync()
        t_nc_ind = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            nc_logits = self.nc_model.task_network(query_tensor)
        self._sync()
        nc_ms = 1000.0 * (time.perf_counter() - t_nc_ind)

        ts_ctx_tensor = self.pool_ds[ts_pool_pos][0].unsqueeze(0).to(self.device)
        self._sync()
        t_ts = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            ts_logits = self.ts_model.task_network(query_tensor, ts_ctx_tensor)
        self._sync()
        ts_ms = 1000.0 * (time.perf_counter() - t_ts)

        pp_ctx_tensor = self.pool_ds[pp_pool_pos][0].unsqueeze(0).to(self.device)
        self._sync()
        t_pp = time.perf_counter()
        with _autocast_context(self.device, self.amp):
            pp_logits = self.paper_model.task_network(query_tensor, pp_ctx_tensor)
        self._sync()
        pp_ms = 1000.0 * (time.perf_counter() - t_pp)

        # Build candidate trace table (all Top-32)
        topk_pos_list = [int(x) for x in topk_idx.detach().cpu().tolist()]
        frz_cos_list = [float(x) for x in frozen_cos.detach().cpu().tolist()]
        sel_cos_list = [float(x) for x in sel_cos.detach().cpu().tolist()]
        frz_c_list = [float(x) for x in frozen_contrib.detach().cpu().tolist()]
        sel_c_list = [float(x) for x in selector_contrib.detach().cpu().tolist()]
        fused_list = [float(x) for x in v2_fused.detach().cpu().tolist()]
        prob_list = [float(x) for x in v2_probs.detach().cpu().tolist()]
        ts_dot_list = [float(x) for x in ts_dots.detach().cpu().tolist()]
        ts_norm_list = [float(x) for x in ts_norms.detach().cpu().tolist()]

        v2_order = sorted(range(k_top), key=lambda i: (-fused_list[i], i))
        v2_ranks = {idx: rank for rank, idx in enumerate(v2_order, start=1)}
        ts_order = sorted(range(k_top), key=lambda i: (-ts_dot_list[i], i))
        ts_ranks = {idx: rank for rank, idx in enumerate(ts_order, start=1)}

        candidates: list[dict[str, Any]] = []
        same_in_topk = 0
        for local_i in range(k_top):
            ppos = topk_pos_list[local_i]
            lbl = self.classes[self._pool_targets[ppos]]
            same_cls = None if target_label is None else (lbl == target_label)
            if same_cls:
                same_in_topk += 1
            s1_rank = local_i + 1
            s2_rank = v2_ranks[local_i]
            n_val = ts_norm_list[local_i]
            n_pct = sum(1 for v in ts_norm_list if v <= n_val) / k_top
            candidates.append(
                {
                    "local_index": local_i,
                    "pool_position": ppos,
                    "dataset_index": int(self.pool_indices[ppos]),
                    "label": lbl,
                    "same_class_as_query": same_cls,
                    "stage1_rank": s1_rank,
                    "stage2_v2_rank": s2_rank,
                    "rank_shift": s1_rank - s2_rank,
                    "frozen_cos": round(frz_cos_list[local_i], 4),
                    "selector_cos": round(sel_cos_list[local_i], 4),
                    "frozen_contrib": round(frz_c_list[local_i], 4),
                    "selector_contrib": round(sel_c_list[local_i], 4),
                    "v2_fused_score": round(fused_list[local_i], 4),
                    "v2_softmax_prob": round(prob_list[local_i], 4),
                    "orig_ts_dot": round(ts_dot_list[local_i], 2),
                    "orig_ts_norm": round(n_val, 3),
                    "orig_ts_norm_pct": round(n_pct, 3),
                    "orig_ts_rank": ts_ranks[local_i],
                    "is_v2_selected": local_i == v2_local,
                    "is_stage1_top1": local_i == 0,
                    "is_orig_ts_selected": local_i == ts_local,
                    "is_paper_tacs_selected": ppos == pp_pool_pos,
                }
            )

        selected_cand = candidates[v2_local]
        second_local = v2_order[1] if len(v2_order) > 1 else v2_local
        score_margin = round(fused_list[v2_local] - fused_list[second_local], 4)

        # Paper TACS stage-1 rank across full pool
        pp_frz_cos = float(all_frz_cos[pp_pool_pos].item())
        pp_stage1_rank_full = int((all_frz_cos > pp_frz_cos).sum().item()) + 1
        pp_label = self.classes[self._pool_targets[pp_pool_pos]]
        ts_cand = candidates[ts_local]

        def _make_model_row(
            key: str,
            name: str,
            badge: str,
            group: str,
            logits: torch.Tensor,
            latency_ms: float,
            ckpt_sha: str,
            ctx_pos: int | None = None,
            ctx_s1_rank: int | None = None,
            ctx_note: str | None = None,
        ) -> dict[str, Any]:
            top5 = _topk_predictions(logits, self.classes, 5)
            pred = top5[0]["label"]
            ctx_label = self.classes[self._pool_targets[ctx_pos]] if ctx_pos is not None else None
            return {
                "key": key,
                "name": name,
                "badge": badge,
                "group": group,
                "prediction": pred,
                "confidence": top5[0]["probability"],
                "correct": None if target_label is None else (pred == target_label),
                "top5": top5,
                "context_pool_pos": ctx_pos,
                "context_label": ctx_label,
                "context_same_class": (
                    None if (target_label is None or ctx_label is None) else (ctx_label == target_label)
                ),
                "context_stage1_rank": ctx_s1_rank,
                "context_note": ctx_note,
                "latency_ms": round(latency_ms, 2),
                "checkpoint_sha256": ckpt_sha,
            }

        ck = self.metadata["checkpoints"]
        v2_row = _make_model_row(
            "two_stage_v2",
            "Two-Stage Improved v2 (Có Context)",
            "Bản nâng cấp v2",
            "Two-Stage v2 (EMA)",
            v2_logits,
            stage1_ms + stage2_ms + stage3_v2_ms,
            ck["two_stage_v2"]["sha256"],
            ctx_pos=v2_pool_pos,
            ctx_s1_rank=selected_cand["stage1_rank"],
            ctx_note=f"Residual Cosine (fused={selected_cand['v2_fused_score']:.2f})",
        )
        v2_frz1_row = _make_model_row(
            "two_stage_v2_stage1_top1",
            "Two-Stage v2 (Nếu giữ GĐ1 #1)",
            "So sánh GĐ1 vs GĐ2",
            "Cùng weights v2",
            v2_frz1_logits,
            stage1_ms + stage3_v2_ms,
            ck["two_stage_v2"]["sha256"],
            ctx_pos=frz1_pool_pos,
            ctx_s1_rank=1,
            ctx_note=f"Frozen GĐ1 #1 (cos={candidates[0]['frozen_cos']:.3f})",
        )
        v2_nc_row = _make_model_row(
            "two_stage_v2_no_context",
            "Two-Stage Improved v2 (Bỏ Context)",
            "Cùng weights v2",
            "Đối chứng cục bộ",
            v2_nc_logits,
            stage3_v2_nc_ms,
            ck["two_stage_v2"]["sha256"],
            ctx_pos=None,
            ctx_s1_rank=None,
            ctx_note="Không ghép context (261 token)",
        )
        nc_row = _make_model_row(
            "no_context",
            "No-context Độc lập (Baseline)",
            "Baseline riêng",
            "Checkpoint độc lập",
            nc_logits,
            nc_ms,
            ck["no_context"]["sha256"],
            ctx_pos=None,
            ctx_s1_rank=None,
            ctx_note="Train độc lập không dùng context",
        )
        ts_row = _make_model_row(
            "two_stage_orig",
            "Two-Stage Gốc (Dot Top-1)",
            "Two-Stage cũ",
            "Checkpoint độc lập",
            ts_logits,
            stage1_ms + ts_ms,
            ck["two_stage"]["sha256"],
            ctx_pos=ts_pool_pos,
            ctx_s1_rank=ts_cand["stage1_rank"],
            ctx_note=f"Dot={ts_cand['orig_ts_dot']:.1f} | ||e_c||={ts_cand['orig_ts_norm']:.2f} (P{ts_cand['orig_ts_norm_pct']*100:.0f})",
        )
        pp_row = _make_model_row(
            "tacs_paper",
            "TACS Đúng Bài báo (Full Pool)",
            "CVPR 2026 Paper",
            "Checkpoint độc lập",
            pp_logits,
            pp_ms,
            ck["tacs_paper"]["sha256"],
            ctx_pos=pp_pool_pos,
            ctx_s1_rank=pp_stage1_rank_full,
            ctx_note=f"Full-pool Dot={pp_best_dot:.1f} | ||e_c||={pp_best_norm:.2f} (P{pp_norm_pct*100:.0f})",
        )

        # Target class probability comparison inside same v2 weights
        target_idx = query_info.get("target_index")
        if target_idx is not None:
            p_with = float(v2_logits.float().softmax(-1)[0, target_idx].item())
            p_without = float(v2_nc_logits.float().softmax(-1)[0, target_idx].item())
            p_delta = round(p_with - p_without, 6)
            p_with = round(p_with, 6)
            p_without = round(p_without, 6)
            if v2_row["correct"] and not v2_nc_row["correct"]:
                flip = "helped"
            elif (not v2_row["correct"]) and v2_nc_row["correct"]:
                flip = "hurt"
            elif v2_row["correct"] and v2_nc_row["correct"]:
                flip = "both_right"
            else:
                flip = "both_wrong"
        else:
            p_with = p_without = p_delta = None
            flip = "unknown"

        tone, summary_text = _summarize_v2_outcome(
            query_info,
            v2_row,
            v2_nc_row,
            nc_row,
            ts_row,
            pp_row,
            reranked=(v2_local != 0),
            stage1_rank=selected_cand["stage1_rank"],
        )

        total_v2_ms = stage1_ms + stage2_ms + stage3_v2_ms
        total_all_ms = total_v2_ms + stage3_v2_nc_ms + contrast_sel_ms + nc_ms + ts_ms + pp_ms

        return {
            "dataset": self.dataset_key,
            "dataset_title": self.spec.title,
            "query": query_info,
            "metadata": self.metadata,
            "timings_ms": {
                "stage1_retrieval": round(stage1_ms, 2),
                "stage2_v2_rerank": round(stage2_ms, 2),
                "stage3_v2_task": round(stage3_v2_ms, 2),
                "stage3_v2_no_context": round(stage3_v2_nc_ms, 2),
                "baselines_comparison": round(contrast_sel_ms + nc_ms + ts_ms + pp_ms, 2),
                "total_v2": round(total_v2_ms, 2),
                "total_all": round(total_all_ms, 2),
            },
            "step1_input": {
                "original_size": [rgb.width, rgb.height],
                "model_input_size": [256, 256],
                "patch_size": 16,
                "num_patches": 256,
                "grid_size": [16, 16],
                "norm_mean": IMAGENET_MEAN,
                "norm_std": IMAGENET_STD,
                "pool_size": len(self.pool_ds),
                "num_classes": self.num_classes,
            },
            "step2_stage1": {
                "encoder": "Frozen DINOv3 ViT-S/16 (384-D, chuẩn hóa L2)",
                "pool_size": len(self.pool_ds),
                "topk_count": k_top,
                "latency_ms": round(stage1_ms, 2),
                "pool_cos_min": round(float(all_frz_cos.min().item()), 4),
                "pool_cos_median": round(float(all_frz_cos.median().item()), 4),
                "pool_cos_max": round(float(all_frz_cos.max().item()), 4),
                "topk_min_cos": round(frz_cos_list[-1], 4),
                "topk_max_cos": round(frz_cos_list[0], 4),
                "same_class_in_topk": None if target_label is None else same_in_topk,
                "top1": candidates[0],
            },
            "step3_stage2_v2": {
                "formula": "s_i = w_frozen · cos_DINO(q, c_i) + exp(logit_scale) · cos_Selector(q, c_i)",
                "w_frozen": round(self.w_frozen, 4),
                "logit_scale": round(self.logit_scale, 4),
                "latency_ms": round(stage2_ms, 2),
                "selected": selected_cand,
                "stage1_top1": candidates[0],
                "reranked": v2_local != 0,
                "rank_delta": selected_cand["stage1_rank"] - 1,
                "score_margin_to_2nd": score_margin,
                "candidates": candidates,
                "old_selectors_contrast": {
                    "two_stage_orig": {
                        "pool_position": ts_pool_pos,
                        "dataset_index": int(self.pool_indices[ts_pool_pos]),
                        "label": ts_cand["label"],
                        "same_class_as_query": ts_cand["same_class_as_query"],
                        "stage1_rank": ts_cand["stage1_rank"],
                        "frozen_cos": ts_cand["frozen_cos"],
                        "dot_score": ts_cand["orig_ts_dot"],
                        "cand_norm": ts_cand["orig_ts_norm"],
                        "norm_percentile": ts_cand["orig_ts_norm_pct"],
                    },
                    "tacs_paper": {
                        "pool_position": pp_pool_pos,
                        "dataset_index": int(self.pool_indices[pp_pool_pos]),
                        "label": pp_label,
                        "same_class_as_query": None if target_label is None else (pp_label == target_label),
                        "stage1_rank_full_pool": pp_stage1_rank_full,
                        "in_stage1_topk": pp_pool_pos in topk_pos_list,
                        "frozen_cos": round(pp_frz_cos, 4),
                        "dot_score": round(pp_best_dot, 2),
                        "cand_norm": round(pp_best_norm, 3),
                        "norm_percentile": round(pp_norm_pct, 3),
                    },
                },
            },
            "step4_patch_fusion": {
                "architecture": "DINOv3PatchTokenTaskNetwork (ViT-S/16, role_v2, EMA weights)",
                "prefix_tokens": n_prefix,
                "query_tokens": 256,
                "context_tokens": 256,
                "total_tokens": total_tok,
                "num_blocks": len(self.v2_model.task_network.backbone.blocks),
                "embed_dim": 384,
                "context_role_norm": round(self.context_role_norm, 4),
                "query_patch_cls_cos": q_grid,
                "context_patch_cls_cos": c_grid,
                "query_patch_raw_range": q_range,
                "context_patch_raw_range": c_range,
                "same_weights_comparison": {
                    "with_context": v2_row,
                    "without_context": v2_nc_row,
                    "with_stage1_top1": v2_frz1_row,
                    "target_prob_with_context": p_with,
                    "target_prob_without_context": p_without,
                    "target_prob_delta": p_delta,
                    "flipped_by_context": flip,
                },
            },
            "step5_comparison": {
                "summary_tone": tone,
                "summary_text": summary_text,
                "models": [v2_row, v2_nc_row, nc_row, ts_row, pp_row],
                "benchmark": self.benchmark_summary,
            },
        }
