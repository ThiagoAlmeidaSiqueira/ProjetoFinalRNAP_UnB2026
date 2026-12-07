import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from harness import TinyLMWrapper
from stat_eval import paired_bootstrap
from train_hier_mem import (
    DocStore, MemConfig, ModelConfig, SparseBank, lm_loss, unflatten_path,
)


class TrainingFixTests(unittest.TestCase):
    def test_leaf_paths_use_global_prefix_indices_at_each_level(self):
        paths = [unflatten_path(leaf, 16, 3) for leaf in range(16 ** 3)]

        self.assertEqual(paths[0], [0, 0, 0])
        self.assertEqual(paths[256], [1, 16, 256])
        self.assertEqual(paths[-1], [15, 255, 4095])
        for level in range(3):
            self.assertEqual(len({path[level] for path in paths}), 16 ** (level + 1))

        with self.assertRaises(ValueError):
            unflatten_path(16 ** 3, 16, 3)

    def test_memory_gradients_accumulate_per_block_before_adam_step(self):
        cfg = ModelConfig(
            vocab_size=8, d_model=4, n_layers=1, d_ff=4,
            n_heads=1, n_kv_heads=1, ctx=2,
        )
        mem = MemConfig(k=2, levels=1, r=[1, 0, 0, 0])
        bank = SparseBank(cfg, mem, "cpu")
        initial = bank.levels[0][0].clone()
        first = bank.fetch([0])
        second = bank.fetch([0])
        first[0]["w"].grad = torch.ones_like(first[0]["w"])
        second[0]["w"].grad = torch.full_like(second[0]["w"], 3.0)

        bank.step([first, second], lr=0.1, betas=(0.0, 0.0))

        self.assertEqual(bank.touched, 1)
        self.assertEqual(bank.state[0][0][2], 1)
        self.assertEqual(bank.updates_by_level, [1])
        self.assertEqual(bank.touched_blocks_by_level, [{0}])
        self.assertTrue(torch.allclose(
            bank.levels[0][0], initial - 0.1, atol=1e-5
        ))

    def test_padding_is_masked_and_long_documents_use_random_windows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "manifest.json").write_text(json.dumps({
                "ctx": 3, "vocab_size": 8, "val_frac": 0.0,
            }), encoding="utf-8")
            np.array([1, 2, 4, 5, 6, 7], dtype=np.uint16).tofile(root / "tokens.bin")
            np.save(root / "docs.npy", np.array([[0, 2, 0], [0, 6, 1]], dtype=np.int64))
            store = DocStore(str(root))

            try:
                x, lengths = store._pack([0, 1], np.random.default_rng(4))
                targets = store.targets(x, lengths)

                self.assertEqual(x[0, 2:].tolist(), [3, 3])
                self.assertEqual(targets[0].tolist(), [2, -100, -100])
                self.assertEqual(int(lengths[1]), 4)
                self.assertIn(x[1, :4].tolist(), (
                    [1, 2, 4, 5], [2, 4, 5, 6], [4, 5, 6, 7]
                ))
            finally:
                store.tokens._mmap.close()

    def test_lm_loss_excludes_masked_targets(self):
        hidden = torch.tensor([[[0.0], [1.0]]])
        head = torch.tensor([[0.0], [1.0], [2.0]])
        targets = torch.tensor([[1, -100]])

        actual = lm_loss(hidden, targets, head)
        expected = F.cross_entropy(
            hidden[:, :1].reshape(-1, 1) @ head.T, targets[:, :1].reshape(-1)
        )

        self.assertTrue(torch.allclose(actual, expected))

    def test_harness_cache_key_covers_the_embedded_query(self):
        wrapper = object.__new__(TinyLMWrapper)
        wrapper._cache = {}
        wrapper.mem = SimpleNamespace(levels=1)
        wrapper.embedder = SimpleNamespace(
            encode=lambda texts: [np.array([float(len(texts[0]))])]
        )
        wrapper.centroids = []
        wrapper.k = 2
        first_text = "x" * 1024 + "first"
        second_text = "x" * 1024 + "second"

        with patch("harness.traverse", side_effect=[0, 1]) as traverse:
            first = wrapper.path_for(first_text)
            second = wrapper.path_for(second_text)
            self.assertEqual(wrapper.path_for(first_text), first)

        self.assertNotEqual(first, second)
        self.assertEqual(traverse.call_count, 2)

    def test_bootstrap_delta_is_weighted_by_valid_tokens(self):
        result = paired_bootstrap(
            np.array([1.0, 3.0]), np.array([0.0, 1.0]),
            n_boot=100, weights=np.array([1.0, 3.0]),
        )

        self.assertEqual(result["delta_nats"], 1.75)


if __name__ == "__main__":
    unittest.main()
