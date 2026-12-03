"""Verified real-checkpoint provenance registry and curated showcase examples for v2 demo."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ..caltech.data import digest, validate_split as validate_caltech_split
from ..pets.data import validate_split as validate_pets_split

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    subtitle: str
    num_classes: int
    pool_size: int
    validation_size: int
    test_size: int
    split_relpath: str
    inventory_relpath: str
    benchmark_relpath: str
    checkpoints: dict[str, tuple[str, str]]  # model_key -> (relpath, expected_sha256)


DATASETS: dict[str, DatasetSpec] = {
    "oxford_iiit_pets": DatasetSpec(
        key="oxford_iiit_pets",
        title="Oxford-IIIT Pets",
        subtitle="37 giống chó & mèo (ảnh nét cao, fine-grained)",
        num_classes=37,
        pool_size=736,
        validation_size=370,
        test_size=3669,
        split_relpath="artifacts/pets_bench/seed44_ep50_v1/split.json",
        inventory_relpath="artifacts/pets_bench/seed44_ep50_v1/inventory.json",
        benchmark_relpath="artifacts/pets_bench/pets_test3669_all4models.json",
        checkpoints={
            "reference_encoder": (
                "artifacts/pets_bench/seed44_ep50_v1/no_context/best_encoder.pt",
                "b8ee2d16a44355f723b8203c39692f00ada2db61edb0786e26039154a8765904",
            ),
            "no_context": (
                "artifacts/pets_bench/seed44_ep50_v1/no_context/checkpoint_best.pt",
                "80906af7a5fd9740449ae5ea466d467c0dfbf80561c14badf5bd006a19701ada",
            ),
            "two_stage": (
                "artifacts/pets_bench/seed44_ep50_v1/two_stage/checkpoint_best.pt",
                "aa8fd6acbbd694a8dcbdccde6b8e4af6dfc0ecc02f28554035bf617942228ec6",
            ),
            "tacs_paper": (
                "artifacts/pets_bench/seed44_ep50_v1/tacs_paper/checkpoint_best.pt",
                "123f2ac1ed863ac155c9b8e515b4f71d05bbe2fc037be54c53053d3fbb92903f",
            ),
            "two_stage_v2": (
                "artifacts/pets_bench/seed44_ep50_v1/two_stage_v2/checkpoint_best.pt",
                "7b419a47c12a6e0c996676fd34eb96387fe69baf10cf304166f4684346643daf",
            ),
        },
    ),
    "caltech101": DatasetSpec(
        key="caltech101",
        title="Caltech-101",
        subtitle="101 lớp đối tượng tự nhiên (tổng quát)",
        num_classes=101,
        pool_size=606,
        validation_size=505,
        test_size=5647,
        split_relpath="artifacts/caltech_demo/seed44_full100_v1/split.json",
        inventory_relpath="artifacts/caltech_demo/seed44_full100_v1/inventory.json",
        benchmark_relpath="artifacts/caltech_demo/caltech101_test5647_all5models.json",
        checkpoints={
            "reference_encoder": (
                "artifacts/caltech_demo/seed44_full100_v1/no_context/best_encoder.pt",
                "44f6e65eda5c73620ef279f437851c7110dfba1b514d80d424245e8292e1c05f",
            ),
            "no_context": (
                "artifacts/caltech_demo/seed44_full100_v1/no_context/checkpoint_best.pt",
                "f2fa1b9f26c162eccf962e02679c08f76545349d69d99e8448b96c00faa9073d",
            ),
            "two_stage": (
                "artifacts/caltech_demo/seed44_full100_v1/two_stage/checkpoint_best.pt",
                "27091fd7ca2405ece49d2fd4ce8b2d08f98c6e1fedad52876cc06ab9b25e5dc5",
            ),
            "tacs_paper": (
                "artifacts/caltech_demo/seed44_tacs_paper_v1/tacs_paper/checkpoint_best.pt",
                "bf4be6162f66eb7e2622f35b7dedf2628d22d8fe52f9d15d5d3f168fe8669770",
            ),
            "two_stage_v2": (
                "artifacts/caltech_demo/seed44_two_stage_v2/two_stage_v2/checkpoint_best.pt",
                "9eb868e87b65e1d78ca94db228843dc0d78d4b6fe5d0e16b11c6be3024c8680f",
            ),
        },
    ),
}


# Authentic examples discovered directly from real validation forward passes on locked checkpoints.
CURATED_EXAMPLES: dict[str, list[dict[str, Any]]] = {
    "oxford_iiit_pets": [
        {
            "id": "pets_hero",
            "label": "🏆 v2 thắng toàn bộ (Maine Coon #203)",
            "split": "validation",
            "position": 203,
            "tone": "help",
            "description": "GĐ2 đảo Maine Coon #3→#1, cứu cả GĐ1 #1 lẫn bỏ context; toàn bộ 4 đối chứng còn lại đều đoán nhầm Ragdoll.",
        },
        {
            "id": "pets_birman",
            "label": "🐱 v2 vượt 3 mô hình cũ (Birman #61)",
            "split": "validation",
            "position": 61,
            "tone": "help",
            "description": "GĐ2 đẩy Birman từ #3→#1 vượt qua Persian, đoán ĐÚNG 74.6% trong khi No-context, Two-Stage gốc & TACS bài báo đều SAI.",
        },
        {
            "id": "pets_rerank30",
            "label": "🔄 Đảo hạng #30→#1 (American Bulldog #16)",
            "split": "validation",
            "position": 16,
            "tone": "help",
            "description": "GĐ1 #1 là Samoyed (gây sai), GĐ2 v2 kéo American Bulldog từ tận hạng #30 lên #1 để lật kết quả thành ĐÚNG.",
        },
        {
            "id": "pets_rerank32",
            "label": "🚀 Kéo từ đáy Top-32 #32→#1 (Russian Blue #276)",
            "split": "validation",
            "position": 276,
            "tone": "ok",
            "description": "Thấy rõ sức mạnh Residual Cosine: kéo đúng Russian Blue từ hạng #32/32 lên #1, còn TACS bài báo kẹt hub Abyssinian.",
        },
        {
            "id": "pets_honest",
            "label": "⚠️ Trung thực: Context nhiễu (Persian #230)",
            "split": "validation",
            "position": 230,
            "tone": "hurt",
            "description": "Trường hợp minh bạch khoa học: v2 chọn ảnh tương đồng Maine Coon khiến đoán lệch, còn bỏ context đoán ĐÚNG Persian.",
        },
    ],
    "caltech101": [
        {
            "id": "caltech_hero",
            "label": "🏆 v2 thắng cả 3 mô hình cũ (kangaroo #273)",
            "split": "validation",
            "position": 273,
            "tone": "help",
            "description": "GĐ1 #1 là beaver, GĐ2 v2 kéo kangaroo #8→#1 → ĐÚNG, còn No-context, Two-Stage gốc & TACS bài báo đều SAI.",
        },
        {
            "id": "caltech_bonsai",
            "label": "🔄 Đảo hạng #15→#1 cứu kết quả (bonsai #63)",
            "split": "validation",
            "position": 63,
            "tone": "help",
            "description": "GĐ1 #1 là flamingo_head (sai) và bỏ context đoán nhầm wheelchair; GĐ2 kéo bonsai #15→#1 lật thành ĐÚNG.",
        },
        {
            "id": "caltech_flamingo",
            "label": "⚡ Context cứu lỗi (flamingo #205)",
            "split": "validation",
            "position": 205,
            "tone": "help",
            "description": "Ghép context flamingo giúp v2 đoán ĐÚNG, trong khi bỏ context cùng weights, No-context & Two-Stage gốc đều nhầm ibis.",
        },
        {
            "id": "caltech_dolphin",
            "label": "🎯 Đảo hạng #22→#1 (dolphin #165)",
            "split": "validation",
            "position": 165,
            "tone": "help",
            "description": "GĐ2 v2 kéo dolphin từ #22→#1 → ĐÚNG, vượt qua Two-Stage gốc (cá sấu) và TACS bài báo (hub headphone).",
        },
        {
            "id": "caltech_honest",
            "label": "⚠️ Trung thực: Context nhiễu (beaver #51)",
            "split": "validation",
            "position": 51,
            "tone": "hurt",
            "description": "Trường hợp trung thực: v2 chọn ảnh ngoại hình giống hedgehog khiến đoán sai, còn bỏ context đoán ĐÚNG beaver.",
        },
    ],
}


def verify_dataset_artifacts(dataset_key: str, *, root: Path = ROOT) -> dict[str, Any]:
    """Strictly verify SHA-256 of every checkpoint and split integrity before loading models."""
    if dataset_key not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_key}")
    spec = DATASETS[dataset_key]
    root = Path(root)

    inv_path = root / spec.inventory_relpath
    split_path = root / spec.split_relpath
    if not inv_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"Missing inventory or split file for {dataset_key}")

    inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if dataset_key == "caltech101":
        validate_caltech_split(split, inventory)
    else:
        validate_pets_split(split, inventory)

    verified_ckpts: dict[str, dict[str, Any]] = {}
    for model_key, (rel, expected_sha) in spec.checkpoints.items():
        ckpt_path = root / rel
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing verified checkpoint for {dataset_key}/{model_key}: {ckpt_path}")
        actual_sha = digest(ckpt_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {dataset_key}/{model_key}: expected {expected_sha}, got {actual_sha}"
            )
        verified_ckpts[model_key] = {"path": ckpt_path, "sha256": actual_sha}

    return {
        "dataset": dataset_key,
        "inventory_path": inv_path,
        "split_path": split_path,
        "inventory_sha256": inventory["inventory_sha256"],
        "split_sha256": digest(split_path),
        "checkpoints": verified_ckpts,
    }


def load_benchmark_summary(dataset_key: str, *, root: Path = ROOT) -> dict[str, Any] | None:
    if dataset_key not in DATASETS:
        return None
    path = Path(root) / DATASETS[dataset_key].benchmark_relpath
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
