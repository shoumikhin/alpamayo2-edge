# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the exported Alpamayo 2 Edge programs with the ExecuTorch runtime.

Usage:
  python examples/executorch_tensorrt/run.py --model-id "$EDGE_MODEL" --check
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_tensorrt_executorch_runtime  # noqa: F401  (registers the TensorRT backend)
from executorch.runtime import Runtime
from host import HostPipeline, Prompt, synthetic_sample

from alpamayo2_edge.checkpoint import load_model
from alpamayo2_edge.helper import prepare_model_inputs, to_device

MAX_PATH_ERROR_M = 0.10  # our tests gave at most 2 cm, and a wrong --steps over 20 cm


class Runner:
    def __init__(self, pte_dir: str, anchor_token: int) -> None:
        self.methods = {
            path.stem: Runtime.get().load_program(path).load_method("forward")
            for path in Path(pte_dir).glob("*.pte")
        }
        if "expert" not in self.methods:  # the last program that export.py writes
            raise FileNotFoundError(f"No complete export in {pte_dir}; run export.py first")
        self.anchor_token = anchor_token
        # If an input of a CUDA graph is at a new address, the call copies all its inputs, in decode
        # and expert also the cache. So the inputs of prefill, decode and expert stay in place.
        prefill, expert = self.methods["prefill"].metadata, self.methods["expert"].metadata
        tokens, images, positions = (prefill.input_tensor_meta(i).sizes() for i in range(3))
        self.tokens = torch.zeros(tokens, dtype=torch.int64).cuda()
        self.images = torch.zeros(images, dtype=torch.bfloat16).cuda()
        self.positions = torch.zeros(positions, dtype=torch.int64).cuda()
        self.noise = torch.zeros(expert.input_tensor_meta(0).sizes()).cuda()
        self.token = torch.zeros(1, 1, dtype=torch.int64).cuda()
        self.length = torch.zeros(1, dtype=torch.int64).cuda()
        self.rope_delta = torch.zeros(1, dtype=torch.int64).cuda()

    def run(
        self, prompt: Prompt, noise: torch.Tensor, seen: dict[tuple[int, int], torch.Tensor]
    ) -> tuple[list[int], torch.Tensor, dict[str, float]]:
        """The reasoning tokens, the action [B, 64, 2] and the milliseconds of each stage.

        ``seen`` maps the camera and time of an image to its embeddings. The call adds new images
        and deletes those older than the prompt's. Use a new one for each drive: times can repeat.
        """
        if noise.shape != self.noise.shape:
            raise ValueError(f"The programs need noise of shape {list(self.noise.shape)}")
        for h, w in prompt.images:
            if f"vision_{h}x{w}" not in self.methods:
                raise ValueError(
                    f"No program for {h}x{w} patches; change host.synthetic_sample and export again"
                )
        times = [time.perf_counter()]
        for buffer, x in zip((self.tokens, self.positions), prompt.padded(self.tokens.shape[1])):
            buffer.copy_(x)
        self.length.fill_(prompt.tokens.shape[1])
        for (h, w), (patches, rows, frames) in prompt.images.items():
            vision = self.methods[f"vision_{h}x{w}"]
            batch = vision.metadata.input_tensor_meta(0).sizes()[0]
            new = [i for i, frame in enumerate(frames) if frame not in seen]
            for start in range(0, len(new), batch):
                ids = (new[start:] * batch)[:batch]  # repeats images to fill the fixed batch
                seen.update(zip([frames[i] for i in ids], vision.execute([patches[ids]])[0]))
            self.images[0, rows] = torch.stack([seen[frame] for frame in frames])
        oldest = min(stamp for _, _, frames in prompt.images.values() for _, stamp in frames)
        for frame in [frame for frame in seen if frame[1] < oldest]:
            del seen[frame]
        torch.cuda.synchronize()
        times.append(time.perf_counter())

        inputs = [self.tokens, self.images, self.positions, self.length]
        # Not cloned: the cache stays in the output memory of prefill.
        token, keys, values = self.methods["prefill"].execute(inputs, clone_outputs=False)
        cache = [*keys, *values]
        tokens = [int(token)]
        times.append(time.perf_counter())

        # The last token, the trajectory anchor, goes through decode too, to be in the cache.
        self.rope_delta.copy_(prompt.rope_delta)
        for column in range(prompt.tokens.shape[1], keys.shape[-1]):
            self.token.fill_(tokens[-1])
            self.length.fill_(column)
            inputs = [self.token, self.length, self.rope_delta, *cache]
            token, key, value = self.methods["decode"].execute(inputs, clone_outputs=False)
            keys[..., column : column + 1] = key
            values[:, :, column : column + 1] = value
            if tokens[-1] == self.anchor_token:
                break
            tokens.append(int(token))
        else:
            raise RuntimeError("The cache is full; raise CACHE_LENGTH and export again")
        torch.cuda.synchronize()
        times.append(time.perf_counter())

        self.noise.copy_(noise)
        self.length.fill_(column + 1)
        inputs = [self.noise, self.length, self.rope_delta, *cache]
        action = self.methods["expert"].execute(inputs)[0].cpu()
        times.append(time.perf_counter())

        stages = ("vision", "prefill", "decode", "expert", "total")
        spans = [b - a for a, b in zip(times, times[1:])] + [times[-1] - times[0]]
        return tokens, action, {name: 1000 * s for name, s in zip(stages, spans)}


def pytorch_reference(
    model_id: str, sample: dict, trajectories: int, steps: int
) -> tuple[list[list[int]], torch.Tensor]:
    """Greedy reasoning tokens and the path [B, 64, 3] of each trajectory of the PyTorch model."""
    model = load_model(model_id, device="cuda", dtype="bfloat16")[0]
    data = to_device(prepare_model_inputs(sample, model.config, model.tokenizer), device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        path, _, _, extra = model.sample_trajectories_from_data(
            data,
            top_k=1,
            num_traj_samples=trajectories,
            diffusion_kwargs={"generator": generator, "inference_step": steps},
            return_extra=True,
        )
    return [ids[ids >= 0].tolist() for ids in extra["generated_ids"]], path[0, 0].cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model-id", required=True, help="Local model directory or Hugging Face repository ID"
    )
    parser.add_argument("--pte-dir", default="outputs/et_trt")
    parser.add_argument(
        "--runs", type=int, default=13, help="Predictions; the first two record CUDA graphs"
    )
    parser.add_argument("--check", action="store_true", help="Compare with the PyTorch model")
    parser.add_argument(
        "--steps", type=int, default=10, help="The --steps of export.py; only --check needs it"
    )
    args = parser.parse_args()

    host = HostPipeline(args.model_id)
    sample = synthetic_sample()
    runner = Runner(args.pte_dir, host.anchor_token)
    # The PyTorch model draws the same noise in pytorch_reference().
    generator = torch.Generator(device="cuda").manual_seed(0)
    noise = torch.randn(runner.noise.shape, device="cuda", generator=generator)
    runs, seen, newest = [], {}, sample["absolute_timestamps"].max()
    for _ in range(args.runs):
        start = time.perf_counter()
        prompt = host.prepare(sample)
        prepare_ms = 1000 * (time.perf_counter() - start)
        tokens, action, times = runner.run(prompt, noise, seen)
        # As in a drive, the next prediction has to encode the newest frame of each camera.
        seen = {frame: x for frame, x in seen.items() if frame[1] < newest}
        runs.append({**times, "prepare": prepare_ms})
        print(" ".join(f"{name} {ms:.1f} ms" for name, ms in runs[-1].items()))
    median = {name: statistics.median(run[name] for run in runs[2:] or runs) for name in runs[0]}
    print("median: " + " ".join(f"{name} {ms:.1f} ms" for name, ms in median.items()))

    paths = host.trajectory(action, prompt)
    if not paths.isfinite().all():
        sys.exit("The path has values that are not finite")
    print(f"reasoning: {host.reasoning_text(tokens)}")
    for x, y, _ in paths[:, -1].tolist():
        print(f"path end after 6.4 s: x {x:.2f} m, y {y:.2f} m")

    if args.check:
        del runner  # frees GPU memory for the PyTorch model
        expected_tokens, expected = pytorch_reference(args.model_id, sample, len(paths), args.steps)
        error = (paths - expected).norm(dim=-1).max().item()
        equal = all(tokens == other for other in expected_tokens)
        print(f"check: tokens equal: {equal}, path error {error * 100:.2f} cm")
        if not equal or not error < MAX_PATH_ERROR_M:
            sys.exit(f"check failed (limit: equal tokens, {MAX_PATH_ERROR_M * 100:.0f} cm)")


if __name__ == "__main__":
    main()
