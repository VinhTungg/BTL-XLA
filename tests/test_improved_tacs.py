"""Unit tests for B1-B5 TACS improvements (cosine selector, entropy, RLOO, schedules, live cand grad)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from tacs.caltech.improved import (
    scheduled_policy_weight,
    scheduled_temperature,
    train_improved_epoch,
)
from tacs.caltech.run import Config, ImprovedConfig, fit
from tacs.losses import TACSLoss
from tacs.model import (
    TACSModel,
    TaskAlignedSelector,
    TinyPatchTokenTaskNetwork,
    TinyVisionEncoder,
)
from tacs.retrieval import TopKContextDataset


class _DummyPoolDataset(Dataset):
    def __init__(self, images: torch.Tensor, targets: torch.Tensor) -> None:
        self.images = images
        self.targets = targets

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        return self.images[idx], int(self.targets[idx])


class _DummyTopKDataset(TopKContextDataset):
    def __init__(self, queries: torch.Tensor, targets: torch.Tensor, pool: _DummyPoolDataset, topk: int = 4) -> None:
        self.queries = queries
        self.targets = targets
        self.candidate_dataset = pool
        self.topk = topk
        self.precompute_time_s = 0.0

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int):
        positions = torch.arange(self.topk, dtype=torch.long)
        return dict(
            query=self.queries[idx],
            target=int(self.targets[idx]),
            candidate_positions=positions,
        )


class ImprovedTACSTest(unittest.TestCase):
    def test_cosine_selector_is_norm_invariant_and_dot_is_unchanged(self):
        torch.manual_seed(0)
        enc = TinyVisionEncoder(8)
        sel_dot = TaskAlignedSelector(enc, temperature=0.1, scoring_mode="dot")
        sel_cos = TaskAlignedSelector(enc, temperature=0.1, scoring_mode="cosine")
        self.assertIsNone(sel_dot.logit_scale)
        self.assertIsNotNone(sel_cos.logit_scale)
        self.assertNotIn("logit_scale", sel_dot.state_dict())

        q = torch.randn(2, 3, 16, 16)
        bank = torch.randn(6, 8)
        bank_scaled = bank.clone()
        bank_scaled[0] *= 50.0  # artificial hub with huge norm

        sel_cos.eval()
        scores_a, _, _, _ = sel_cos.forward_embedding_bank(q, bank)
        scores_b, _, _, _ = sel_cos.forward_embedding_bank(q, bank_scaled)
        self.assertTrue(torch.allclose(scores_a, scores_b, atol=1e-5))

    def test_tacs_loss_entropy_and_label_smoothing(self):
        torch.manual_seed(1)
        model = TACSModel(
            num_classes=5,
            embedding_dim=8,
            temperature=0.5,
            encoder=TinyVisionEncoder(8),
            task_network=TinyPatchTokenTaskNetwork(5, 8),
            selector_scoring_mode="cosine",
        )
        q = torch.randn(4, 3, 16, 16)
        c = torch.randn(4, 3, 3, 16, 16)
        y = torch.tensor([0, 1, 2, 3])
        out = model(q, c)
        criterion = TACSLoss(policy_weight=0.5, aux_query_weight=0.5, entropy_weight=0.05, label_smoothing=0.1)
        loss_out = criterion(out, y)
        loss_out.total.backward()
        self.assertTrue(torch.isfinite(loss_out.total))
        self.assertIsNotNone(model.selector.logit_scale.grad)
        self.assertGreater(model.selector.logit_scale.grad.abs().item(), 0.0)

    def test_schedules(self):
        self.assertEqual(scheduled_policy_weight(1, 1.0, 10), 0.0)
        self.assertEqual(scheduled_policy_weight(10, 1.0, 10), 0.0)
        self.assertAlmostEqual(scheduled_policy_weight(15, 1.0, 10), 0.5)
        self.assertAlmostEqual(scheduled_policy_weight(20, 1.0, 10), 1.0)
        self.assertAlmostEqual(scheduled_policy_weight(50, 1.0, 10), 1.0)

        self.assertAlmostEqual(scheduled_temperature(1, 100, 1.0, 0.1), 1.0)
        self.assertAlmostEqual(scheduled_temperature(100, 100, 1.0, 0.1), 0.1)
        mid = scheduled_temperature(50, 100, 1.0, 0.1)
        self.assertGreater(mid, 0.4)
        self.assertLess(mid, 0.7)

    def test_improved_epoch_gradients_and_fit_roundtrip(self):
        torch.manual_seed(42)
        pool_imgs = torch.rand(6, 3, 16, 16)
        pool_tgts = torch.arange(6) % 5
        q_imgs = torch.rand(8, 3, 16, 16)
        q_tgts = torch.arange(8) % 5
        pool = _DummyPoolDataset(pool_imgs, pool_tgts)
        ds = _DummyTopKDataset(q_imgs, q_tgts, pool, topk=4)
        loader = DataLoader(ds, batch_size=4, shuffle=False)

        model = TACSModel(
            num_classes=101,
            embedding_dim=8,
            temperature=1.0,
            detach_candidate_embeddings=True,
            encoder=TinyVisionEncoder(8),
            task_network=TinyPatchTokenTaskNetwork(101, 8),
            selector_scoring_mode="cosine",
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        res = train_improved_epoch(
            model,
            loader,
            opt,
            torch.device("cpu"),
            gradient_accumulation_steps=1,
            policy_weight=1.0,
            aux_query_weight=0.5,
            entropy_weight=0.01,
            label_smoothing=0.1,
            rloo_samples=2,
            live_candidate_grad=True,
            bank_refresh_steps=1,
        )
        self.assertIn("policy_entropy", res)
        self.assertGreater(res["policy_entropy"], 0.0)
        self.assertEqual(res["optimizer_steps"], 2)

        # Verify ImprovedConfig preserves base Config and fits cleanly
        cfg = ImprovedConfig(
            baseline="two_stage",
            epochs=2,
            warmup_epochs=0,
            gradient_accumulation_steps=1,
            policy_warmup_epochs=1,
            bank_refresh_steps=1,
        )
        base_fields = set(asdict(Config(baseline="two_stage")).keys())
        self.assertTrue(base_fields.issubset(set(asdict(cfg).keys())))

        inventory = dict(classes=[str(i) for i in range(101)], inventory_sha256="unit")
        with tempfile.TemporaryDirectory() as temp:
            result = fit(cfg, model, loader, loader, temp, inventory, torch.device("cpu"))
            self.assertEqual(result["status"], "complete")
            metrics = json.loads((Path(temp) / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics["history"]), 2)
            self.assertEqual(metrics["history"][0]["policy_weight"], 0.0)
            self.assertGreater(metrics["history"][1]["policy_weight"], 0.0)
            self.assertGreater(
                metrics["history"][0]["selector_temperature"],
                metrics["history"][1]["selector_temperature"],
            )


if __name__ == "__main__":
    unittest.main()
