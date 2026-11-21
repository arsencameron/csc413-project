import unittest

import torch
from torch.utils.data import RandomSampler, SequentialSampler

from lob.stub_data import make_loaders


class StubDataTests(unittest.TestCase):
    def test_shapes_types_horizons_and_partial_batches(self):
        for T in (1, 17, 100):
            for k in (10, 20, 30, 50, 100):
                with self.subTest(T=T, k=k):
                    loaders = make_loaders(T=T, k=k, batch_size=4, sizes=(9, 7, 5))
                    for loader, size in zip(loaders, (9, 7, 5)):
                        batches = list(loader)
                        x, y = batches[0]
                        self.assertEqual(x.shape, (4, T, 40))
                        self.assertEqual(x.dtype, torch.float32)
                        self.assertEqual(y.shape, (4,))
                        self.assertEqual(y.dtype, torch.int64)
                        self.assertEqual(sum(len(y) for _, y in batches), size)
                        self.assertEqual(set(loader.dataset.tensors[1].tolist()), {0, 1, 2})
                    self.assertIsInstance(loaders[0].sampler, RandomSampler)
                    self.assertIsInstance(loaders[1].sampler, SequentialSampler)
                    self.assertIsInstance(loaders[2].sampler, SequentialSampler)

    def test_seeded_independent_splits_and_stable_samples(self):
        first = make_loaders(T=2, seed=7, sizes=(9, 9, 9), batch_size=4)
        second = make_loaders(T=2, seed=7, sizes=(9, 9, 9), batch_size=4)
        original = first[0].dataset.tensors[0].clone()
        for left, right in zip(first, second):
            for (x1, y1), (x2, y2) in zip(left, right):
                self.assertTrue(torch.equal(x1, x2))
                self.assertTrue(torch.equal(y1, y2))
        list(first[0])
        self.assertTrue(torch.equal(original, first[0].dataset.tensors[0]))
        self.assertFalse(torch.equal(original, first[1].dataset.tensors[0]))
        self.assertFalse(torch.equal(original, first[2].dataset.tensors[0]))
        changed = make_loaders(T=2, seed=8, sizes=(9, 9, 9))
        self.assertFalse(torch.equal(original, changed[0].dataset.tensors[0]))

    def test_does_not_change_global_rng(self):
        state = torch.random.get_rng_state()
        make_loaders(T=2, sizes=(3, 3, 3))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_invalid_arguments(self):
        for kwargs in (
            {"T": 0}, {"T": 1.5}, {"T": True}, {"k": 15},
            {"batch_size": 0}, {"seed": -1}, {"seed": 2**32},
            {"sizes": (3, 3)}, {"sizes": (3, 2, 3)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_loaders(**kwargs)
