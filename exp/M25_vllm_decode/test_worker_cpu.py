"""Exercise the MRV1 hook using CPU input metadata and stubbed graph calls."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from commopt_m25.worker import M25Runner


class RunnerTests(TestCase):
    def runner(self, tokens, fused=True, prefilling=False):
        runner = object.__new__(M25Runner)
        runner.m25_hidden = 8192
        runner.m25_fused = fused
        runner.m25_trace_path = None
        runner.input_batch = SimpleNamespace(
            num_computed_tokens_cpu_tensor=torch.full((tokens,), 128),
            num_prompt_tokens_cpu_tensor=torch.full((tokens,), 129 if prefilling else 128),
        )
        return runner

    def test_real_one_token_prompt_is_not_eligible(self):
        runner = self.runner(1, prefilling=True)
        desc = SimpleNamespace(num_tokens=1)
        with patch.object(GPUModelRunner, "_determine_batch_execution_and_padding",
                          return_value=(CUDAGraphMode.NONE, desc, False, None, None)) as stock:
            runner._determine_batch_execution_and_padding(1, 1, [1], 1)
        self.assertTrue(stock.call_args.kwargs["force_eager"])
        self.assertFalse(runner.m25_step.decode)
        self.assertIsNone(runner.m25_step.kernel)

    def test_decode_and_dummy_capture_choose_same_64_variant(self):
        for extra in ({}, {"force_uniform_decode": True}):
            runner = self.runner(64, prefilling=bool(extra))
            desc = SimpleNamespace(num_tokens=64)
            with patch.object(GPUModelRunner, "_determine_batch_execution_and_padding",
                              return_value=(CUDAGraphMode.FULL, desc, False, None, None)):
                runner._determine_batch_execution_and_padding(64, 64, [1] * 64, 1, **extra)
            self.assertEqual(runner.m25_step.kernel, "h8192_two_rotated")
            self.assertEqual(runner.m25_step.dummy, bool(extra))

    def test_successful_graph_replay_uses_existing_entry(self):
        runner = self.runner(63)
        desc = SimpleNamespace(num_tokens=63)
        with patch.object(GPUModelRunner, "_determine_batch_execution_and_padding",
                          return_value=(CUDAGraphMode.FULL, desc, False, None, None)):
            runner._determine_batch_execution_and_padding(63, 63, [1] * 63, 1)
        runner.m25_trace_path = "trace"
        runner.model = SimpleNamespace(concrete_cudagraph_entries={"63": SimpleNamespace(cudagraph=object())})
        contexts = SimpleNamespace(batch_descriptor="63", cudagraph_runtime_mode=CUDAGraphMode.FULL)
        emitted = []
        runner.m25_trace = emitted.append
        with patch("commopt_m25.worker.get_forward_context", return_value=contexts), patch.object(
            GPUModelRunner, "_model_forward", return_value="hidden_result"
        ):
            self.assertEqual(runner._model_forward(), "hidden_result")
        self.assertEqual(len(emitted), 1)
        self.assertTrue(emitted[0]["present"])
        self.assertEqual(emitted[0]["kernel"], "h8192_one")
        self.assertIsNone(runner.m25_step)


if __name__ == "__main__":
    main()
