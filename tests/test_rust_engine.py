from __future__ import annotations

import os
import unittest

from src.skeai import engine
from src.skeai.rust_engine import is_available
from src.skeai.tensor import Tensor


@unittest.skipUnless(is_available(), "Build the Rust core to run Rust bridge tests.")
class RustEngineTests(unittest.TestCase):
    def test_rust_matmul_matches_reference(self) -> None:
        previous = os.environ.get("SKEAI_MATMUL_BACKEND")
        os.environ["SKEAI_MATMUL_BACKEND"] = "rust"
        try:
            left = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            right = Tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
            self.assertEqual(
                left.matmul(right).to_list(),
                [[58.0, 64.0], [139.0, 154.0]],
            )
        finally:
            if previous is None:
                os.environ.pop("SKEAI_MATMUL_BACKEND", None)
            else:
                os.environ["SKEAI_MATMUL_BACKEND"] = previous

    def test_rust_and_cpp_matrix_results_match(self) -> None:
        left = Tensor([[0.25, -1.5], [2.0, 3.25]])
        right = Tensor([[4.0, 0.5, -2.0], [1.25, 2.0, 0.75]])
        expected = engine.matmul(
            left._storage, right._storage, 2, 2, 2, 3
        ).to_list()
        previous = os.environ.get("SKEAI_MATMUL_BACKEND")
        os.environ["SKEAI_MATMUL_BACKEND"] = "rust"
        try:
            actual = left.matmul(right).to_list()
        finally:
            if previous is None:
                os.environ.pop("SKEAI_MATMUL_BACKEND", None)
            else:
                os.environ["SKEAI_MATMUL_BACKEND"] = previous
        for actual_row, expected_row in zip(actual, expected):
            for actual_value, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual_value, expected_value, places=12)


if __name__ == "__main__":
    unittest.main()
