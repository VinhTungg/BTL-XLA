"""Unit tests for Two-Stage Improved v2 interactive step-by-step demo (CPU fixtures, zero GPU needed)."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from PIL import Image
import torch
from torch import nn

from tacs.v2_demo.__main__ import main as cli_main
from tacs.v2_demo.artifacts import CURATED_EXAMPLES, DATASETS, verify_dataset_artifacts
from tacs.v2_demo.engine import V2DemoEngine, load_external_image
from tacs.v2_demo.server import create_server


class _DummyBackbone(nn.Module):
    def __init__(self, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(num_blocks)])
        self.fc_norm = nn.Identity()
        self.head_drop = nn.Identity()


class _DummyTaskNet(nn.Module):
    def __init__(self, with_ctx_logits: list[float], no_ctx_logits: list[float], embed_dim: int = 8) -> None:
        super().__init__()
        self.backbone = _DummyBackbone()
        self.context_role_embedding = nn.Parameter(torch.ones(1, 1, embed_dim) * 0.5)
        self.head = nn.Linear(embed_dim, len(with_ctx_logits))
        self._with_ctx = torch.tensor([with_ctx_logits], dtype=torch.float32)
        self._no_ctx = torch.tensor([no_ctx_logits], dtype=torch.float32)
        self._embed_dim = embed_dim

    def _forward_tokens(self, query, context, context_proxy=None, context_patch_proxy=None):
        # Return [1, 517, D] = 5 prefix + 256 query + 256 context tokens
        tokens = torch.zeros(1, 517, self._embed_dim, dtype=torch.float32)
        tokens[0, 0, 0] = 1.0
        for i in range(256):
            tokens[0, 5 + i, 0] = (i + 1) / 256.0
            tokens[0, 5 + i, 1] = 0.25
            tokens[0, 5 + 256 + i, 0] = (256 - i) / 256.0
            tokens[0, 5 + 256 + i, 1] = 0.25
        return tokens

    def forward(self, query, context=None):
        return self._with_ctx.clone() if context is not None else self._no_ctx.clone()


class _FixedTaskHeadNet(_DummyTaskNet):
    """Returns deterministic logits even through head(fc_norm(tokens[:, 0]))."""

    def __init__(self, with_ctx_logits: list[float], no_ctx_logits: list[float], embed_dim: int = 8) -> None:
        super().__init__(with_ctx_logits, no_ctx_logits, embed_dim)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor(with_ctx_logits, dtype=torch.float32))


class V2DemoUnitTests(unittest.TestCase):
    def test_curated_examples_are_within_valid_bounds(self):
        for ds_key, spec in DATASETS.items():
            examples = CURATED_EXAMPLES.get(ds_key, [])
            self.assertGreaterEqual(len(examples), 4)
            for ex in examples:
                self.assertEqual(ex["split"], "validation")
                self.assertTrue(0 <= ex["position"] < spec.validation_size)

    def test_verify_artifacts_rejects_unknown_dataset_and_hash_tamper(self):
        with self.assertRaises(ValueError):
            verify_dataset_artifacts("unknown_dataset")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = DATASETS["oxford_iiit_pets"]
            inv_path = root / spec.inventory_relpath
            split_path = root / spec.split_relpath
            inv_path.parent.mkdir(parents=True, exist_ok=True)
            # Minimal valid-ish files; hash check should fail on missing or wrong checkpoint
            with patch("tacs.v2_demo.artifacts.validate_pets_split", return_value=None):
                inv_path.write_text(json.dumps({"inventory_sha256": "abc"}), encoding="utf-8")
                split_path.write_text(json.dumps({"protocol": "x"}), encoding="utf-8")
                for _, (rel, _) in spec.checkpoints.items():
                    p = root / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"tampered-bytes")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    verify_dataset_artifacts("oxford_iiit_pets", root=root)

    def test_load_external_image_safety_and_closed_set_warning(self):
        buf = io.BytesIO()
        Image.new("RGBA", (64, 48), (120, 80, 200, 255)).save(buf, format="PNG")
        img, meta = load_external_image(buf.getvalue(), "my_cat.png", "oxford_iiit_pets")
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(meta["original_size"], [64, 48])
        self.assertIsNone(meta["target"])
        self.assertIn("37 lớp", meta["warning"])

        with self.assertRaises(OSError):
            load_external_image(b"not-an-image", "bad.jpg", "caltech101")

        with patch("PIL.Image.open") as mocked_open:
            mocked_open.return_value.__enter__.return_value = SimpleNamespace(width=5000, height=4000)
            with self.assertRaisesRegex(ValueError, "16 megapixel"):
                load_external_image(b"fake", "huge.jpg", "caltech101")

    def _build_fixture_engine(self) -> V2DemoEngine:
        eng = V2DemoEngine.__new__(V2DemoEngine)
        eng.dataset_key = "oxford_iiit_pets"
        eng.spec = DATASETS["oxford_iiit_pets"]
        eng.device = torch.device("cpu")
        eng.amp = False
        eng.classes = ["CatA", "CatB", "DogC", "DogD", "DogE"]
        eng.num_classes = 5
        eng.transform = lambda im: torch.zeros(3, 16, 16)
        eng.pool_indices = [10, 20, 30, 40]
        eng._pool_targets = [0, 1, 2, 3]
        eng.pool_ds = [(torch.zeros(3, 16, 16), t) for t in eng._pool_targets]
        eng.w_frozen = 5.0
        eng.logit_scale = 6.0
        eng.context_role_norm = 1.23

        # Pool frozen embeddings: candidate 0 has highest frozen_cos=0.9, candidate 2 has frozen_cos=0.7
        eng.frozen_encoder = lambda q: torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        eng.pool_frz = torch.tensor(
            [
                [0.9, 0.4359, 0.0, 0.0],  # stage1 #1 (CatA)
                [0.8, 0.6, 0.0, 0.0],     # stage1 #2 (CatB)
                [0.7, 0.7141, 0.0, 0.0],  # stage1 #3 (DogC) -> will be promoted by v2 selector!
                [0.5, 0.866, 0.0, 0.0],   # stage1 #4 (DogD)
            ],
            dtype=torch.float32,
        )

        # V2 selector: candidate 2 gets selector_cos=1.0 -> fused = 5*0.7 + 6*1.0 = 9.5 > cand 0 (5*0.9 + 6*0.1 = 5.1)
        eng.v2_model = SimpleNamespace(
            selector=SimpleNamespace(encoder=lambda q: torch.tensor([[0.0, 1.0, 0.0, 0.0]])),
            task_network=_FixedTaskHeadNet(with_ctx_logits=[0.1, 0.2, 5.0, 0.1, 0.0], no_ctx_logits=[3.0, 0.2, 0.1, 0.1, 0.0]),
        )
        eng.pool_v2 = torch.tensor(
            [
                [0.995, 0.1, 0.0, 0.0],
                [0.98, 0.2, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.995, 0.1, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        # Two-stage orig: candidate 3 has huge norm (hub/norm bias)
        eng.ts_model = SimpleNamespace(
            selector=SimpleNamespace(encoder=lambda q: torch.tensor([[1.0, 0.0, 0.0, 0.0]])),
            task_network=_FixedTaskHeadNet(with_ctx_logits=[0.1, 0.2, 0.1, 4.0, 0.0], no_ctx_logits=[0.1, 0.2, 0.1, 4.0, 0.0]),
        )
        eng.pool_ts = torch.tensor(
            [[1.0, 0, 0, 0], [1.0, 0, 0, 0], [1.0, 0, 0, 0], [50.0, 0, 0, 0]],
            dtype=torch.float32,
        )

        # Paper TACS: full-pool dot picks candidate 1
        eng.paper_model = SimpleNamespace(
            selector=SimpleNamespace(encoder=lambda q: torch.tensor([[1.0, 0.0, 0.0, 0.0]])),
            task_network=_FixedTaskHeadNet(with_ctx_logits=[0.1, 4.0, 0.1, 0.1, 0.0], no_ctx_logits=[0.1, 4.0, 0.1, 0.1, 0.0]),
        )
        eng.pool_pp = torch.tensor(
            [[1.0, 0, 0, 0], [99.0, 0, 0, 0], [1.0, 0, 0, 0], [1.0, 0, 0, 0]],
            dtype=torch.float32,
        )
        eng.pool_pp_norms = eng.pool_pp.norm(dim=-1)

        eng.nc_model = SimpleNamespace(
            task_network=_FixedTaskHeadNet(with_ctx_logits=[4.0, 0.1, 0.1, 0.1, 0.0], no_ctx_logits=[4.0, 0.1, 0.1, 0.1, 0.0])
        )
        eng.benchmark_summary = None
        eng.metadata = {
            "dataset": "oxford_iiit_pets",
            "checkpoints": {
                "two_stage_v2": {"sha256": "sha_v2"},
                "no_context": {"sha256": "sha_nc"},
                "two_stage": {"sha256": "sha_ts"},
                "tacs_paper": {"sha256": "sha_pp"},
                "reference_encoder": {"sha256": "sha_enc"},
            },
        }
        return eng

    def test_predict_exact_residual_rerank_and_5step_trace(self):
        eng = self._build_fixture_engine()
        img = Image.new("RGB", (120, 80), (10, 20, 30))
        report = eng.predict(
            img,
            {"kind": "validation", "position": 0, "filename": "dogc.jpg", "target": "DogC", "target_index": 2},
        )
        s3 = report["step3_stage2_v2"]
        self.assertTrue(s3["reranked"])
        self.assertEqual(s3["selected"]["label"], "DogC")
        self.assertEqual(s3["selected"]["stage1_rank"], 3)
        self.assertEqual(s3["selected"]["stage2_v2_rank"], 1)
        self.assertEqual(s3["selected"]["rank_shift"], 2)
        self.assertAlmostEqual(s3["selected"]["v2_fused_score"], 5.0 * 0.7 + 6.0 * 1.0, places=3)

        # Old selectors contrast catches norm bias & full-pool hub
        self.assertEqual(s3["old_selectors_contrast"]["two_stage_orig"]["label"], "DogD")
        self.assertEqual(s3["old_selectors_contrast"]["tacs_paper"]["label"], "CatB")

        # Step 4 genuine 16x16 patch alignment map bounds
        s4 = report["step4_patch_fusion"]
        self.assertEqual(s4["total_tokens"], 517)
        self.assertEqual(len(s4["query_patch_cls_cos"]), 16)
        self.assertEqual(len(s4["query_patch_cls_cos"][0]), 16)
        self.assertTrue(all(0.0 <= v <= 1.0 for row in s4["query_patch_cls_cos"] for v in row))
        self.assertEqual(s4["same_weights_comparison"]["flipped_by_context"], "helped")

        # Step 5: 5 distinct models, v2 right, same-weights no-context wrong, separate checkpoints carry own SHAs
        models = {m["key"]: m for m in report["step5_comparison"]["models"]}
        self.assertTrue(models["two_stage_v2"]["correct"])
        self.assertFalse(models["two_stage_v2_no_context"]["correct"])
        self.assertEqual(models["two_stage_v2"]["checkpoint_sha256"], "sha_v2")
        self.assertEqual(models["two_stage_v2_no_context"]["checkpoint_sha256"], "sha_v2")
        self.assertEqual(models["no_context"]["checkpoint_sha256"], "sha_nc")
        self.assertEqual(models["two_stage_orig"]["checkpoint_sha256"], "sha_ts")
        self.assertEqual(models["tacs_paper"]["checkpoint_sha256"], "sha_pp")

        # External image (target=None) must never grade right/wrong
        ext_report = eng.predict(
            img,
            {"kind": "external", "position": None, "filename": "x.jpg", "target": None, "target_index": None},
        )
        for m in ext_report["step5_comparison"]["models"]:
            self.assertIsNone(m["correct"])

    def test_http_server_routes_and_path_traversal_guard(self):
        fake_ctrl = SimpleNamespace(
            state_payload=lambda: {"active_dataset": "oxford_iiit_pets", "datasets": []},
            list_items=lambda split, q, lim: [{"position": 0, "label": "Beagle"}],
            predict_split=lambda split, pos: {"ok": True, "split": split, "position": pos},
            predict_upload=lambda fn, data_url: {"ok": True, "filename": fn},
            switch_dataset=lambda ds: {"active_dataset": ds},
            get_image_bytes=lambda kind, pos, sz: b"\xff\xd8\xff",
        )
        server = create_server(fake_ctrl, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["active_dataset"], "oxford_iiit_pets")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict",
                data=json.dumps({"split": "validation", "position": 7}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(json.loads(resp.read())["position"], 7)

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/static/../__init__.py")
            self.assertEqual(ctx.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_headless_rejects_out_of_range_before_loading(self):
        with patch("tacs.v2_demo.__main__.V2DemoEngine") as mock_eng:
            rc = cli_main(["--dataset", "oxford_iiit_pets", "--headless", "--split", "validation", "--position", "999"])
            self.assertEqual(rc, 1)
            mock_eng.assert_not_called()


if __name__ == "__main__":
    unittest.main()
