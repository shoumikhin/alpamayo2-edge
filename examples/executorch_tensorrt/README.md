<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Alpamayo 2 Edge on ExecuTorch with TensorRT

[ExecuTorch](https://github.com/pytorch/executorch) is PyTorch's solution for deploying
models on devices. This example exports Alpamayo 2 Edge to ExecuTorch programs in which
[Torch-TensorRT](https://github.com/pytorch/TensorRT) engines run the whole model on the GPU,
and runs them with the ExecuTorch runtime.

```
camera patches --> vision_<H>x<W> --> image embeddings
prompt tokens, image embeddings --> prefill --> first token, KV cache
token, KV cache --> decode --> next token, and the token's keys and values for the cache
noise, KV cache --> expert --> action --> 64 future positions
```

## How it works

- Each program is one TensorRT engine with fixed shapes and no state. Its inputs and outputs stay in
  GPU memory. One vision program takes two images per call (front cameras), the second takes four.
  `decode` runs once per token, `expert` runs all flow-matching steps in one call.
- The programs run the modules of the loaded model under BF16 autocast, as the PyTorch path does.
  `model.py` replaces the MLP layers of the language model with faster ones, and the attention of
  the text models with one that reads a KV cache held by the runner. The vision encoder runs all
  images of a call as one batch. Its layers use FP32 for the residual sums and the input of GELU.
  The prompt is padded to a fixed length.
- `host.py` prepares the prompt and turns the action into positions with this package. For your
  data, give `HostPipeline.prepare` a sample in the format of `load_physical_aiavdataset`.

## Setup

This package pins PyTorch 2.8, but Torch-TensorRT 2.15 needs PyTorch 2.15, so use a separate
environment. It needs an NVIDIA driver for CUDA 13 (580 or newer), and on aarch64 glibc 2.39 or
newer. It takes 11 GB of disk, the model 5.3 GB and the programs 10.3 GB. The programs need 11.4 GiB
of GPU memory. The `dataset` extra is only for recordings (`load_physical_aiavdataset`). From the
repository root:

```bash
uv venv --python 3.12 .work/venv-executorch
source .work/venv-executorch/bin/activate
uv pip install --override examples/executorch_tensorrt/overrides.txt \
  "torch_tensorrt[executorch]==2.15.0" -e ".[dataset]"
```

Download the model as in [Download the model for local use](../../README.md#download-the-model-for-local-use),
so `$EDGE_MODEL` points at the model directory. Use the same model version for `export.py` and
`run.py`.

## Export and run

TensorRT builds an engine for the GPU and the TensorRT version that it runs on, so export on
the device that runs the programs (about 20 minutes).

```bash
python examples/executorch_tensorrt/export.py --model-id "$EDGE_MODEL"
python examples/executorch_tensorrt/run.py --model-id "$EDGE_MODEL" --check
```

The first command writes five programs (two for vision) to `outputs/et_trt`. It stops if programs
are already there. Use `export.py --output-dir` and `run.py --pte-dir` for another export. The
second command runs a synthetic driving sample and prints the times, the reasoning and the end of
the path. `--check` runs the PyTorch model on the same sample and noise, and fails unless the tokens
are equal and the paths at most 10 cm apart. On this sample they were at most 2 cm apart in our
tests. On another one, `--check` can fail although the programs are right, because BF16 rounding
moves the path.

`export.py --trajectories 6 --steps 5` exports programs that predict six paths (trajectories) per
call, from one reasoning, with five flow-matching steps. Then `run.py --check` needs `--steps 5`
too.

A prediction takes 22 images: 3 or 5 of each of six cameras, from the last 2 seconds. In a drive, an
earlier prediction has encoded some of them. `run` encodes only the images that are not in the
dictionary `seen`, and deletes old entries. Put such a script next to `run.py`, and make `host`,
`runner` and `noise` as `run.py` does:

```python
seen = {}  # a new one for each drive
for sample in drive:
    prompt = host.prepare(sample)
    tokens, action, _ = runner.run(prompt, noise, seen)
    paths = host.trajectory(action, prompt)  # [trajectories, 64, 3], in meters
```

`run` finds an image by its camera and its time in `absolute_timestamps`, so all times of a drive
must come from one clock. `prepare` stops if a sample has two different images of a camera with the
same time.

On the A100, this loop made a prediction every 0.24 to 0.31 s in a simulated drive with 540x960
frames, and every 0.32 to 0.44 s with 1080x1920 frames (medians, the longer times with a busy CPU).
On the Jetson AGX Thor, it was every 0.43 to 0.45 s with both. `run` took 0.16 to 0.20 s on the A100
and 0.35 s on the Jetson, with 12 to 18 new images. The reasoning had 6 tokens, and the cameras gave
10 frames per second. A prediction takes images from 0, 0.1, 0.5, 1 and 2 s before its start. With
faster cameras, start each prediction a multiple of 0.1 s after the one before, for example 0.5 s.
Otherwise almost all images are new (about 20 of 22 at 30 frames per second).

## Results

Milliseconds of `Runner.run`, and of the same work in PyTorch 2.15, for one trajectory, ten
flow-matching steps and greedy reasoning. `HostPipeline.prepare` comes first and is not in the
table. On the server with the A100, it took 0.07 to 0.12 s for 540x960 frames and 0.14 to 0.24 s for
1080x1920 frames. On the Jetson, it took 0.06 to 0.08 s for both.

| | New images | 6 tokens | 15 tokens | 26 tokens |
| --- | --- | --- | --- | --- |
| A100, this example | 6 | 143 | 184 | 234 |
| A100, this example | 22 | 203 | 246 | 299 |
| A100, PyTorch with `--accel tuned` | 22 | 217 | 252 | 296 |
| A100, PyTorch | 22 | 828 | 1,144 | 1,529 |
| Jetson AGX Thor, this example | 6 | 303 | 448 | 626 |
| Jetson AGX Thor, this example | 22 | 399 | 544 | 720 |
| Jetson AGX Thor, PyTorch with `--accel tuned` | 22 | 590 (November 2026, includes a few ms of prompt preparation) | not measured | not measured |
| Jetson AGX Thor, PyTorch | 22 | 1,043 | 1,240 | 1,479 |

With a prediction every 0.1 s, 6 images are new. The loop above does not reach this rate. In the
first prediction of a drive, all 22 are new. PyTorch always encodes all 22. Patched to keep the
embeddings too, tuned PyTorch took 150, 186 and 230 ms for 6 new images on the A100. The times are
medians after a warm-up. Only the last row shows the fastest of three runs. On the A100, this
example and PyTorch took turns. The Jetson ran in MAXN mode. `run.py` measures the case with 6 new
images and 6 tokens. The inputs for 15 and 26 tokens are not in this repository. On Thor, NVIDIA's
[recipes](https://github.com/NVlabs/alpamayo-recipes) are faster.

BF16 rounding moves the path, in PyTorch too. On 156 and 157 of 160 inputs (random images, drawings
and photos), two exports on the A100 gave the same tokens as the PyTorch model in FP32. The largest
distance between the two paths was then 5.1 and 5.6 cm for the median input, and 49 cm for the worst
one. For PyTorch in BF16, it was 156 to 159 inputs, 5.5 to 6.2 cm and 41 cm. On the Jetson, the
tokens were the same on 30 of 32 drawings. With other tokens, the path can move by meters.

## Limitations

- Recordings from a car are not tested.
- Only the driving prompt works, not questions about images (VQA).
- The reasoning is greedy. PyTorch samples with top-p 0.98 at temperature 0.6 by default.
- The programs fit 16:9 camera frames of 315x560 or larger. For others, change `synthetic_sample` in
  `host.py` and export again.
- A prompt can have 3,328 tokens, and the synthetic sample has 3,256. For 4:3 frames (3,340 tokens)
  or a longer navigation text, also raise `PROMPT_LENGTH` in `model.py` before the export.
- The attention of `decode`, and of `expert` for one trajectory, can be wrong without an error if a
  cached token scores more than 135 above the best new token (at most 46 in our tests).
- The weights of the language model and of the vision encoder are in GPU memory twice.
