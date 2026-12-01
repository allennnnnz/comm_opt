"""CPU checks of dispatch and full-forward ordering. No vLLM worker is started."""

from itertools import product
from struct import pack, unpack
from types import SimpleNamespace
from unittest import TestCase, main

from build import SOURCE, integration_source
from commopt_m25.dispatch import CAPTURE_SIZES, Step, choose_step, pure_decode, select_kernel
from commopt_m25.model import install_forward, local_projection


class PolicyTests(TestCase):
    def test_pure_decode_excludes_single_token_prefill(self):
        self.assertTrue(pure_decode([1, 1], [6, 8], [6, 6]))
        self.assertFalse(pure_decode([1, 1], [0, 8], [1, 6]))
        self.assertFalse(pure_decode([1, 2], [6, 8], [6, 6]))
        self.assertFalse(pure_decode([], [], []))

    def test_route_is_based_on_effective_count(self):
        self.assertEqual(select_kernel(5120, 64, 64, True), "h5120_one")
        for n in (16, 32, 48, 63):
            self.assertEqual(select_kernel(8192, n, n, True), "h8192_one")
        self.assertEqual(select_kernel(8192, 64, 64, True), "h8192_two_rotated")
        self.assertIsNone(select_kernel(8192, 64, 64, False))
        self.assertEqual(select_kernel(8192, 1, 1, True), "h8192_one")
        self.assertEqual(select_kernel(5120, 1, 1, True), "h5120_one")
        self.assertIsNone(select_kernel(8192, 65, 65, True))
        self.assertIsNone(select_kernel(4096, 64, 64, True))
        with self.assertRaisesRegex(RuntimeError, "wrong M25 kernel"):
            choose_step(8192, 63, 64, True, "FULL")

    def test_all_supported_graph_shapes_are_unambiguous(self):
        def padded(n):
            return next(size for size in CAPTURE_SIZES if size >= n)

        for width, n in product((5120, 8192), range(1, 65)):
            step = choose_step(width, n, padded(n), True, "FULL")
            self.assertEqual(step.kernel, select_kernel(width, n, n, True))
        self.assertEqual(padded(63), 63)
        self.assertEqual(padded(64), 64)


class SourceTests(TestCase):
    def test_snapshot_includes_both_changes_without_mutating_base(self):
        original = SOURCE.read_text()
        snapshot = integration_source(original)
        self.assertNotIn("a.slot_rows", original)
        self.assertIn("(size_t)a.slot_rows * a.gpr * 64", snapshot)
        self.assertIn("const uint4 ar = pack8<T>(f);", snapshot)
        self.assertIn("FUSED_ROTATE_PEERS", snapshot)

    def test_adjacent_shapes_use_disjoint_halves(self):
        def slots(t, parity, hidden):
            gpr = (hidden + 239) // 240
            rows = (t + 7) // 8
            stride = 8 * gpr * 64
            return {
                parity * 8 * stride + rank * stride + j * gpr * 64 + g * 64
                for rank, j, g in product(range(8), range(rows), range(gpr))
                if rank * rows + j < t
            }

        for h, t1, t2 in product((5120, 8192), (1, 9, 32, 48, 63, 64), (1, 9, 32, 48, 63, 64)):
            self.assertTrue(slots(t1, 0, h).isdisjoint(slots(t2, 1, h)))

    def test_fp16_rounding_example(self):
        def fp16(number):
            return unpack("<e", pack("<e", number))[0]

        total = 1 + 2**-11
        residual = 2**-11
        self.assertEqual(fp16(fp16(total) + residual), 1)
        self.assertEqual(fp16(total + residual), 1 + 2**-10)


class ModelTests(TestCase):
    def test_projection_flag_restored_on_failure(self):
        linear = SimpleNamespace(reduce_results=True, bias=None)

        def fail():
            self.assertFalse(linear.reduce_results)
            raise RuntimeError("failure")

        with self.assertRaisesRegex(RuntimeError, "failure"):
            local_projection(linear, fail)
        self.assertTrue(linear.reduce_results)

    def test_full_forward_edges_preserve_same_residual_and_final_norm(self):
        embedding = object()
        events = []

        class Projection:
            def __init__(self, tag, key):
                setattr(self, key, SimpleNamespace(reduce_results=True, bias=None))
                self.tag, self.key = tag, key

            def __call__(self, *args, **kwargs):
                if getattr(self, self.key).reduce_results:
                    raise ValueError("projection already reduced")
                events.append(self.tag)
                return self.tag

        def norm0(value):
            self.assertIs(value, embedding)
            events.append("initial_norm")
            return "initial_norm"

        model = SimpleNamespace(
            start_layer=0,
            end_layer=2,
            layers=[
                SimpleNamespace(input_layernorm=norm0, post_attention_layernorm="post0",
                                self_attn=Projection("attn0", "o_proj"), mlp=Projection("mlp0", "down_proj")),
                SimpleNamespace(input_layernorm="input1", post_attention_layernorm="post1",
                                self_attn=Projection("attn1", "o_proj"), mlp=Projection("mlp1", "down_proj")),
            ],
            norm="final_norm",
            embed_input_ids=lambda _: embedding,
            forward=lambda *_: "stock",
        )

        def storage(partial, residual, norm, route, layer, location):
            self.assertIs(residual, embedding)
            self.assertEqual(route, "h8192_two_rotated")
            events.append((partial, norm, layer, location))
            return norm

        step = Step(64, 64, True, "NONE", "h8192_two_rotated", False)
        install_forward(model, storage, lambda: step)
        ids = SimpleNamespace(shape=(64,))
        self.assertEqual(model.forward(ids, None), "final_norm")
        self.assertEqual(events, ["initial_norm", "attn0", ("attn0", "post0", 0, "attention"),
                                  "mlp0", ("mlp0", "input1", 0, "mlp"),
                                  "attn1", ("attn1", "post1", 1, "attention"),
                                  "mlp1", ("mlp1", "final_norm", 1, "mlp")])
        step = None
        self.assertEqual(model.forward(ids, None), "stock")


if __name__ == "__main__":
    main()
