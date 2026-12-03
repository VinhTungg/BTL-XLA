"""Unit tests for Oxford-IIIT Pets split, configs, and integrity checks."""
from __future__ import annotations

from collections import Counter
import unittest

from tacs.pets.data import NUM_CLASSES, make_split, validate_split
from tacs.pets.run import make_config


class PetsTest(unittest.TestCase):
    def test_stratified_split_is_disjoint_and_balanced(self):
        inv = dict(
            classes=[f"breed_{i}" for i in range(NUM_CLASSES)],
            inventory_sha256="unit-pets",
            trainval_items=[
                dict(file=f"images/{c}_{i}.jpg", target=c, sha256=f"{c}-{i}", width=400, height=300)
                for c in range(NUM_CLASSES)
                for i in range(100)
            ],
            test_items=[],
        )
        sp = make_split(inv, seed=42)
        validate_split(sp, inv)
        self.assertEqual(len(sp["candidate_pool"]), NUM_CLASSES * 20)
        self.assertEqual(len(sp["validation"]), NUM_CLASSES * 10)
        self.assertEqual(len(sp["query_train"]), NUM_CLASSES * 70)
        self.assertEqual(len(set(sp["query_train"]) & set(sp["candidate_pool"])), 0)
        self.assertEqual(len(set(sp["query_train"]) & set(sp["validation"])), 0)
        self.assertEqual(len(set(sp["candidate_pool"]) & set(sp["validation"])), 0)
        self.assertEqual(set(Counter(inv["trainval_items"][i]["target"] for i in sp["validation"]).values()), {10})

    def test_all4_configs_valid(self):
        for name in ("no_context", "two_stage", "tacs_paper", "two_stage_v2"):
            cfg = make_config(name, epochs=50, seed=44)
            self.assertEqual(cfg.batch_size * cfg.gradient_accumulation_steps, 64)
            self.assertEqual(cfg.num_classes, NUM_CLASSES)


if __name__ == "__main__":
    unittest.main()
