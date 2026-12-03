"""Unit tests for Two-Stage Improved v2 (Exact ST Patch Grad, Residual Prior, LLRD, EMA)."""
from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from tacs.caltech.improved_v2 import (
    ModelEMA,
    build_llrd_optimizer_and_scheduler,
    evaluate_improved_v2,
    train_improved_v2_epoch,
)
from tacs.model import TACSModel, TinyPatchTokenTaskNetwork, TinyVisionEncoder


class _ScoredTopKDataset(Dataset):
    def __init__(self, q_imgs, q_tgts, topk=4):
        self.q_imgs = q_imgs
        self.q_tgts = q_tgts
        self.topk = topk

    def __len__(self):
        return len(self.q_imgs)

    def __getitem__(self, idx):
        return {
            "query": self.q_imgs[idx],
            "target": int(self.q_tgts[idx]),
            "candidate_positions": torch.arange(self.topk, dtype=torch.long),
            "similarity_scores": torch.linspace(0.9, 0.2, self.topk),
        }


class ImprovedV2Test(unittest.TestCase):
    def test_residual_prior_st_patch_grad_llrd_and_ema(self):
        torch.manual_seed(0)
        D = 8
        model = TACSModel(
            num_classes=5,
            embedding_dim=D,
            temperature=0.5,
            detach_candidate_embeddings=True,
            encoder=TinyVisionEncoder(D),
            task_network=TinyPatchTokenTaskNetwork(5, D),
            selector_scoring_mode="cosine",
            init_logit_scale=5.0,
            use_residual_prior=True,
            init_frozen_weight=5.0,
        )
        self.assertIsNotNone(model.selector.frozen_prior_weight)
        self.assertIsNotNone(model.selector.logit_scale)

        opt, sched = build_llrd_optimizer_and_scheduler(
            model, backbone_lr=1e-4, selector_lr=5e-5, head_lr=3e-4, epochs=5, warmup_epochs=1
        )
        self.assertGreaterEqual(len(opt.param_groups), 2)
        ema = ModelEMA(model, decay=0.99)

        pool_imgs = torch.rand(6, 3, 16, 16)
        pool_tgts = torch.arange(6) % 5
        q_imgs = torch.rand(8, 3, 16, 16)
        q_tgts = torch.arange(8) % 5
        loader = DataLoader(_ScoredTopKDataset(q_imgs, q_tgts, topk=4), batch_size=4, shuffle=False)

        before_fw = float(model.selector.frozen_prior_weight.item())
        before_ls = float(model.selector.logit_scale.item())
        res = train_improved_v2_epoch(
            model,
            loader,
            opt,
            torch.device("cpu"),
            pool_images_cpu=pool_imgs,
            ema=ema,
            gradient_accumulation_steps=1,
            policy_weight=0.5,
            aux_query_weight=0.5,
            entropy_weight=0.005,
            label_smoothing=0.0,
            rloo_samples=2,
            live_candidate_grad=True,
        )
        sched.step()
        self.assertEqual(res["optimizer_steps"], 2)
        self.assertEqual(ema.num_updates, 2)
        self.assertNotEqual(float(model.selector.frozen_prior_weight.item()), before_fw)
        self.assertNotEqual(float(model.selector.logit_scale.item()), before_ls)

        # Verify EMA state roundtrip
        saved_ema = ema.state_dict()
        ema2 = ModelEMA(model, decay=0.5)
        ema2.load_state_dict(saved_ema)
        self.assertEqual(ema2.num_updates, 2)

        ev = evaluate_improved_v2(
            ema2.module,
            loader,
            torch.device("cpu"),
            pool_images_cpu=pool_imgs,
            pool_targets_cpu=pool_tgts,
        )
        self.assertIn("frozen_prior_weight", ev)
        self.assertIn("selector_logit_scale", ev)
        self.assertGreaterEqual(ev["unique_contexts"], 1)


if __name__ == "__main__":
    unittest.main()
