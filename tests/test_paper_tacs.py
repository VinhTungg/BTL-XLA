"""Unit tests verifying mathematical faithfulness of Paper TACS (Guo et al., CVPR 2026)."""
from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tacs.caltech.paper_tacs import (
    _encode_pool_banks,
    _forward_paper_microbatch,
    evaluate_paper_tacs,
    train_paper_tacs_epoch,
)
from tacs.model import TACSModel, TinyPatchTokenTaskNetwork, TinyVisionEncoder


class PaperTACSTest(unittest.TestCase):
    def test_exact_st_gumbel_patch_gradient_matches_explicit_mixture(self):
        """ST Gumbel-Softmax patch proxy must produce IDENTICAL forward & backward to explicit sum_i w_i * patches_i."""
        torch.manual_seed(7)
        B, N, C, H, W, D = 2, 5, 3, 16, 16, 8
        model = TACSModel(
            num_classes=4,
            embedding_dim=D,
            temperature=0.1,
            detach_candidate_embeddings=False,
            encoder=TinyVisionEncoder(D),
            task_network=TinyPatchTokenTaskNetwork(4, D),
            selector_scoring_mode="dot",
        )
        model.train()
        q = torch.randn(B, C, H, W)
        pool_imgs = torch.randn(N, C, H, W)
        y = torch.tensor([0, 2])

        # Compute explicit patch embeddings for pool
        with torch.no_grad():
            cand_bank = model.selector.encoder(pool_imgs)  # [N, D]
            pool_patches = model.task_network._patch_tokens(pool_imgs)  # [N, L, D]
            pool_patches_flat = pool_patches.flatten(1)  # [N, L*D]

        # Path A: our paper_tacs forward (live_candidate_grad=False to compare pure patch ST grad)
        torch.manual_seed(123)
        ctx_logits_a, _, scores_a, chosen_a = _forward_paper_microbatch(
            model, q, y, pool_imgs, cand_bank, pool_patches_flat,
            torch.device("cpu"), tau=0.1, live_candidate_grad=False,
        )
        loss_a = F.cross_entropy(ctx_logits_a, y)
        grad_enc_a = torch.autograd.grad(loss_a, list(model.selector.encoder.parameters()), retain_graph=True)

        # Path B: explicit ST Gumbel-Softmax sum_i w_i * pool_patches[i]
        torch.manual_seed(123)
        q_emb_b = model.selector.encoder(q)
        scores_b = q_emb_b @ cand_bank.T
        u = torch.rand(scores_b.shape).clamp(1e-10, 1.0 - 1e-10)
        g = -torch.log(-torch.log(u))
        soft_w = F.softmax((scores_b + g) / 0.1, dim=-1)
        hard_w = F.one_hot(soft_w.argmax(dim=-1), num_classes=N).to(soft_w.dtype)
        st_w = hard_w - soft_w.detach() + soft_w
        # Explicit mixture of pool patches (matches exact ST formula)
        mix_patches = torch.einsum("bn,nld->bld", st_w, pool_patches)
        # Feed through task network manually using patch_positions + type embeddings
        tn = model.task_network
        q_tok = tn._patch_tokens(q)
        pos = tn.position_embedding[:, 1 : q_tok.size(1) + 1]
        tokens = torch.cat(
            [
                tn.cls_token.expand(B, -1, -1) + tn.position_embedding[:, :1],
                q_tok + pos + tn.query_type_embedding,
                mix_patches + pos + tn.context_type_embedding,
            ],
            dim=1,
        )
        ctx_logits_b = tn.head(tn.norm(tn.blocks(tokens))[:, 0])
        loss_b = F.cross_entropy(ctx_logits_b, y)
        grad_enc_b = torch.autograd.grad(loss_b, list(model.selector.encoder.parameters()))

        self.assertTrue(torch.allclose(ctx_logits_a, ctx_logits_b, atol=1e-5))
        for ga, gb in zip(grad_enc_a, grad_enc_b):
            self.assertTrue(torch.allclose(ga, gb, atol=1e-5))

    def test_live_candidate_grad_and_effective_batch_epoch(self):
        """Full paper TACS epoch updates selector (via z_q + z_c) and task network cleanly."""
        torch.manual_seed(42)
        D = 8
        model = TACSModel(
            num_classes=5,
            embedding_dim=D,
            temperature=0.1,
            detach_candidate_embeddings=True,
            encoder=TinyVisionEncoder(D),
            task_network=TinyPatchTokenTaskNetwork(5, D),
            selector_scoring_mode="dot",
        )
        pool_imgs = torch.rand(10, 3, 16, 16)
        pool_tgts = torch.arange(10) % 5
        q_imgs = torch.rand(8, 3, 16, 16)
        q_tgts = torch.arange(8) % 5
        loader = DataLoader(TensorDataset(q_imgs, q_tgts), batch_size=2, shuffle=False)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        sel_before = [p.detach().clone() for p in model.selector.encoder.parameters()]
        task_before = [p.detach().clone() for p in model.task_network.parameters()]

        tr = train_paper_tacs_epoch(
            model,
            loader,
            opt,
            torch.device("cpu"),
            pool_images_cpu=pool_imgs,
            gradient_accumulation_steps=4,
            policy_weight=1.0,
            tau=0.1,
            live_candidate_grad=True,
        )
        self.assertEqual(tr["optimizer_steps"], 1)
        self.assertAlmostEqual(tr["replay_max_reward_delta"], 0.0, places=5)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(sel_before, model.selector.encoder.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(task_before, model.task_network.parameters())))

        ev = evaluate_paper_tacs(
            model,
            loader,
            torch.device("cpu"),
            pool_images_cpu=pool_imgs,
            pool_targets_cpu=pool_tgts,
        )
        self.assertGreaterEqual(ev["unique_contexts"], 1)
        self.assertLessEqual(ev["unique_contexts"], 10)


if __name__ == "__main__":
    unittest.main()
