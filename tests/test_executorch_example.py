"""The scripts of the ExecuTorch example on the CPU, with a stand-in for TensorRT and ExecuTorch."""

import importlib
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from test_accel import ANCHOR, _image_inputs, _sample_with_prefix_cache, _tiny_model
from torch.utils._pytree import tree_flatten, tree_leaves, tree_unflatten

STUBS = """torch_tensorrt torch_tensorrt_executorch_runtime executorch executorch.exir
    executorch.exir.passes executorch.exir.passes.propagate_device_config executorch.runtime"""


class _Engine:
    """An exported program with fixed input shapes, whose outputs stay in the same memory."""

    def __init__(self, program, inputs):
        leaves, self.spec = tree_flatten(tuple(inputs))
        self.module, self.shapes = program.module(), [x.shape for x in leaves]
        self.calls, self.outputs = [], None
        self.graph = SimpleNamespace(nodes=[SimpleNamespace(op="call", target="_run_on_acc_0")])
        self.metadata = SimpleNamespace(
            input_tensor_meta=lambda i: SimpleNamespace(sizes=lambda: self.shapes[i])
        )

    @torch.no_grad()
    def execute(self, inputs, clone_outputs=True):
        assert [x.shape for x in inputs] == self.shapes
        self.calls.append([x.data_ptr() for x in inputs])
        outputs = tree_leaves(self.module(*tree_unflatten(inputs, self.spec)))
        self.outputs = self.outputs or [x.clone() for x in outputs]
        for memory, x in zip(self.outputs, outputs):
            memory.copy_(x)
        return [x.clone() for x in self.outputs] if clone_outputs else self.outputs


@pytest.fixture(scope="module", params=[1, 3])
def example(request, tmp_path_factory):
    """The tiny model through export.py, and what run.py needs for a prediction."""
    folder, engines, stub = tmp_path_factory.mktemp("programs"), {}, MagicMock()

    def save(engine, path, **options):
        Path(path).touch()
        engines[Path(path).stem] = engine

    stub.compile, stub.save = _Engine, save
    stub.Runtime.get().load_program = lambda path: SimpleNamespace(
        load_method=lambda name: engines[path.stem]
    )
    with pytest.MonkeyPatch.context() as patch:
        for name in STUBS.split():
            patch.setitem(sys.modules, name, stub)
        patch.setattr(torch.nn.Module, "cuda", lambda module: module)
        patch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)
        patch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
        patch.setattr(torch.cuda, "synchronize", lambda: None)
        patch.syspath_prepend(Path(__file__).parents[1] / "examples/executorch_tensorrt")
        for name in ("model", "host", "export", "run"):
            patch.delitem(sys.modules, name, raising=False)
        host, export, run = map(importlib.import_module, ("host", "export", "run"))

        model, inputs = _tiny_model(patch), _image_inputs(last_token=1)
        # After token 1, the best tokens are 103 and 115, of trajectories, and 2, EOS. Then comes 4.
        model.vlm.lm_head.weight.data[[103, 115, 4], 1] = torch.tensor([3.0, 2.0, 0.5])
        model.vlm.lm_head.weight.data[[104, 2], 4] = 2.0  # they would also win after token 4
        inputs["camera_indices"] = torch.tensor([3, 0, 2, 0, 1])  # not in the order of the images
        inputs["absolute_timestamps"] = torch.tensor([1, 1, 1, 0, 1])
        expected = _sample_with_prefix_cache(model, inputs, num_traj_sets=request.param)

        model.config.save_pretrained(folder)
        patch.setattr(host, "resolve_checkpoint", lambda model_id: folder)
        patch.setattr(host, "prepare_model_inputs", lambda data, config, tokenizer: data)
        patch.setattr(host, "fuse_traj_tokens", lambda a, b, ids, *args: ids)
        patch.setattr(export, "synthetic_sample", lambda: inputs)
        patch.setattr(export, "load_model", lambda *args, **kwargs: [model])
        options = ["--trajectories", str(request.param), "--steps", "3", "--model-id", ""]
        patch.setattr(sys, "argv", ["", *options, "--output-dir", str(folder)])
        with pytest.MonkeyPatch.context() as other:  # other lengths than model.py has later
            for module in (sys.modules["model"], export):
                other.setattr(module, "PROMPT_LENGTH", 64)
                other.setattr(module, "CACHE_LENGTH", 96)
            export.main()
        runner = run.Runner(folder, ANCHOR)
        runner.images = runner.images.float()  # the tiny model is in FP32
        noise = torch.randn(runner.noise.shape, generator=torch.Generator().manual_seed(3))
        yield host.HostPipeline(""), runner, inputs, noise, expected


def test_prediction_matches_pytorch(example):
    pipeline, runner, inputs, noise, ((expected, _, _, extra), expected_cache) = example
    prompt = pipeline.prepare(inputs)
    tokens, action, _ = runner.run(prompt, noise, {})
    assert tokens == [4, 5, 6, 7, 8, ANCHOR] == extra["generated_ids"][0, :-1].tolist()
    # Decode positions barely move the path, but they set the keys of the reasoning.
    _, keys, values = runner.methods["prefill"].outputs
    columns = torch.stack([keys.mT, values], dim=1)[..., : expected_cache.shape[-2], :]
    torch.testing.assert_close(columns, expected_cache[:, :, 0], rtol=1e-6, atol=1e-6)
    path = pipeline.trajectory(action, prompt)
    torch.testing.assert_close(path, expected[0, :, 0], rtol=0, atol=3e-7)


def test_only_new_images_are_encoded(example):
    pipeline, runner, inputs, noise, _ = example
    vision, seen = [m for name, m in runner.methods.items() if name.startswith("vision")], {}
    runner.run(pipeline.prepare(inputs), noise, seen)
    assert set(seen) == {(0, 0), (0, 1), (1, 1), (2, 1), (3, 1)}  # camera and time
    assert [m.shapes[0][0] for m in vision] == [2, 2]  # one image of each camera
    # One moment later, the newest frame of camera 0 is its older one, and only one image is new.
    data = {**inputs["tokenized_data"]}
    data["pixel_values"] = data["pixel_values"].clone()
    data["pixel_values"][:32] = inputs["tokenized_data"]["pixel_values"][16:48]
    times = torch.tensor([1, 2, 1, 1, 1])
    prompt = pipeline.prepare({**inputs, "tokenized_data": data, "absolute_timestamps": times})
    calls = [len(method.calls) for method in vision]
    runner.run(prompt, noise, seen)
    new = [(m.shapes[0][0], len(m.calls) - n) for m, n in zip(vision, calls) if len(m.calls) > n]
    assert new == [(2, 1)]  # the images of a call, and the calls
    assert set(seen) == {(0, 1), (0, 2), (1, 1), (2, 1), (3, 1)}  # not the oldest image
    images = runner.images.clone()
    runner.run(prompt, noise, {})
    torch.testing.assert_close(images, runner.images)


def test_inputs_stay_in_place(example):
    """Otherwise a CUDA graph copies all inputs of the call, also the cache."""
    pipeline, runner, inputs, noise, _ = example
    for x in [(pipeline.prepare(inputs), noise.clone(), {}) for _ in range(2)]:  # both stay alive
        runner.run(*x)
    for name in ("prefill", "decode", "expert"):
        calls = runner.methods[name].calls
        assert calls == calls[:1] * len(calls)


def test_attention_with_large_scores_matches_pytorch():
    model = Path(__file__).parents[1] / "examples/executorch_tensorrt/model.py"
    attention = runpy.run_path(str(model))["attention"]
    torch.manual_seed(0)
    q = 30 * torch.randn(1, 4, 1, 8)  # scores up to 112 above the one of the token itself
    k, v = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
    keys, values = torch.randn(1, 2, 8, 12), torch.randn(1, 2, 12, 8)
    cache = keys, values, torch.tensor([9])  # columns 9 to 11 are not used yet
    output = attention(SimpleNamespace(layer_idx=0), q, k, v, None, 8**-0.5, cache=cache)[0]
    k, v = torch.cat((keys.mT[:, :, :9], k), dim=2), torch.cat((values[:, :, :9], v), dim=2)
    k, v = k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(output.transpose(1, 2), expected, rtol=0, atol=1e-4)


def test_prompt_that_does_not_fit_fails(example):
    pipeline, runner, inputs, noise, _ = example
    prompt = pipeline.prepare(inputs)
    prompt.tokens = torch.zeros(1, 65, dtype=torch.int64)
    with pytest.raises(ValueError, match="65 prompt tokens, the programs take 64"):
        runner.run(prompt, noise, {})
    # The images are named first, because another sample also has another number of tokens.
    prompt.images[2, 2] = prompt.images[4, 4]
    with pytest.raises(ValueError, match="No program for 2x2 patches"):
        runner.run(prompt, noise, {})


def test_different_images_with_one_time_fail(example):
    pipeline, _, inputs, _, _ = example
    data = {**inputs, "absolute_timestamps": torch.ones(5, dtype=torch.int64)}
    with pytest.raises(ValueError, match="images of camera 0 at time 1"):
        pipeline.prepare(data)
    pixels = torch.zeros_like(inputs["tokenized_data"]["pixel_values"])  # one frame twice
    pipeline.prepare({**data, "tokenized_data": {**data["tokenized_data"], "pixel_values": pixels}})


def test_noise_of_another_batch_size_fails(example):
    pipeline, runner, inputs, noise, _ = example
    with pytest.raises(ValueError, match="noise of shape"):
        runner.run(pipeline.prepare(inputs), noise[0], {})


def test_reasoning_longer_than_the_cache_fails(example, monkeypatch):
    pipeline, runner, inputs, noise, _ = example
    decode, prompt = MagicMock(return_value=(0, 0, 0)), pipeline.prepare(inputs)
    monkeypatch.setattr(runner.methods["decode"], "execute", decode)
    with pytest.raises(RuntimeError, match="raise CACHE_LENGTH"):
        runner.run(prompt, noise, {})
    assert decode.call_count == 96 - prompt.tokens.shape[1]


def test_programs_of_two_exports_are_not_mixed(example, tmp_path):
    with pytest.raises(FileExistsError):
        sys.modules["export"].main()  # into the directory of the first export
    (tmp_path / "prefill.pte").touch()  # an export that stopped
    with pytest.raises(FileNotFoundError, match="run export.py"):
        sys.modules["run"].Runner(tmp_path, ANCHOR)
