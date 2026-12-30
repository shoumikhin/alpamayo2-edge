# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export Alpamayo 2 Edge to ExecuTorch programs, each one TensorRT engine.

TensorRT builds the engines for the GPU it runs on, so export on the target device.

Usage:
  python examples/executorch_tensorrt/export.py --model-id "$EDGE_MODEL"
"""

import argparse
from pathlib import Path

import torch
import torch_tensorrt
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig
from host import HostPipeline, synthetic_sample
from model import CACHE_LENGTH, PROMPT_LENGTH, Decode, Expert, Prefill, Vision

from alpamayo2_edge.checkpoint import load_model


def export(module: torch.nn.Module, args: tuple, path: Path) -> None:
    print(f"Building {path}...", flush=True)
    program = torch.export.export(module.cuda(), args, strict=False)
    compiled = torch_tensorrt.compile(program, inputs=list(args))
    calls = [str(n.target) for n in compiled.graph.nodes if n.op.startswith("call")]
    if [name for name in calls if "getitem" not in name] != ["_run_on_acc_0"]:
        raise RuntimeError(f"TensorRT does not run all of {path.stem}: {calls}")
    # The method takes and returns the caller's GPU tensors.
    config = ExecutorchBackendConfig(
        propagate_device_config=PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
        ),
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False),
    )
    torch_tensorrt.save(
        compiled, str(path), output_format="executorch", backend_config=config, use_cuda_graphs=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model-id", required=True, help="Local model directory or Hugging Face repository ID"
    )
    parser.add_argument("--output-dir", type=Path, default="outputs/et_trt")
    parser.add_argument("--trajectories", type=int, default=1, help="Trajectories per call")
    parser.add_argument("--steps", type=int, default=10, help="Flow-matching steps")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.glob("*.pte")):  # run.py would load them too
        raise FileExistsError(f"{args.output_dir} has programs; delete them or set --output-dir")

    host = HostPipeline(args.model_id)
    prompt = host.prepare(synthetic_sample())
    tokens, positions = prompt.padded(PROMPT_LENGTH)
    blocked = host.blocked_token_ids()
    model = load_model(args.model_id, device="cuda", dtype="bfloat16")[0]
    model.expert.diffusion.num_inference_steps = args.steps
    config = model.vlm.config.text_config
    layer = (config.num_key_value_heads, CACHE_LENGTH, config.head_dim)
    with model.device:
        images = torch.zeros(1, PROMPT_LENGTH, config.hidden_size, dtype=model.dtype)
        noise = torch.zeros(args.trajectories, *model.expert.action_space.get_action_space_dims())
        values = [torch.zeros(layer, dtype=model.dtype) for _ in range(config.num_hidden_layers)]
        length = torch.tensor([prompt.tokens.shape[1]])
    keys = [v.mT.contiguous() for v in values]

    with torch.no_grad():
        programs = {}
        for (h, w), (patches, _, frames) in prompt.images.items():
            batch = len({camera for camera, _ in frames})  # as many images as cameras
            programs[f"vision_{h}x{w}"] = (Vision(model, (h, w)), (patches[:batch],))
        programs["prefill"] = (Prefill(model, blocked), (tokens, images, positions, length))
        position = (length, prompt.rope_delta)
        programs["decode"] = (Decode(model, blocked), (tokens[:, :1], *position, keys, values))
        programs["expert"] = (Expert(model), (noise, *position, keys, values))
        for name, (module, inputs) in programs.items():
            export(module, inputs, args.output_dir / f"{name}.pte")


if __name__ == "__main__":
    main()
