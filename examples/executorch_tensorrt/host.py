# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The steps before and after the exported programs. They do not load the model weights."""

import json
from dataclasses import dataclass
from typing import Any

import hydra.utils
import torch

from alpamayo2_edge.checkpoint import resolve_checkpoint
from alpamayo2_edge.config import Alpamayo2EdgeConfig, normalize_checkpoint_config
from alpamayo2_edge.helper import prepare_model_inputs
from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
from alpamayo2_edge.models.token_utils import extract_text_tokens
from alpamayo2_edge.models.utils import fuse_traj_tokens
from alpamayo2_edge.sample import canonical_frame_order


@dataclass
class Prompt:
    """The inputs of the programs, in GPU memory, and the driven path, in CPU memory."""

    tokens: torch.Tensor  # [1, length] int64
    positions: torch.Tensor  # [3, 1, length] int64 mRoPE positions
    rope_delta: torch.Tensor  # [1] int64, the next position minus the number of tokens so far
    # Per patch grid (H, W): patches [B, H * W, 768], the prompt rows of their embeddings, and the
    # camera and time of each image.
    images: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]]
    history: list[torch.Tensor]  # positions [1, 20, 3] and rotations [1, 20, 3, 3]

    def padded(self, size: int) -> list[torch.Tensor]:
        """The tokens and positions, padded at the end to the ``size`` that the programs take."""
        n = self.tokens.shape[1]
        if n > size:
            raise ValueError(
                f"{n} prompt tokens, the programs take {size}; raise PROMPT_LENGTH and export again"
            )
        return [torch.nn.functional.pad(x, (0, size - n)) for x in (self.tokens, self.positions)]


class HostPipeline:
    def __init__(self, model_id: str) -> None:
        path = resolve_checkpoint(model_id)
        raw = json.loads((path / "config.json").read_text())
        config = Alpamayo2EdgeConfig(**normalize_checkpoint_config(raw))
        config._name_or_path = str(path)
        self.config = config
        # Without weights: only the tokenizers, get_rope_index and the generation config are used.
        with torch.device("meta"):
            self.model = Alpamayo2Edge(config)
        # The loaded model keeps the action statistics in its weight dtype.
        self.action_space = hydra.utils.instantiate(config.expert_config.action_space_cfg).to(
            torch.bfloat16
        )
        self.anchor_token = config.traj_ids["future_start"]

    def blocked_token_ids(self) -> list[int]:
        """Tokens the reasoning may not contain, as in the model's own sampler."""
        config, ids = self.config, self.config.traj_ids
        eos = self.model.vlm.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        return [
            *range(ids["history_id0"], ids["history_id0"] + config.history_vocab_size),
            *range(ids["future_id0"], ids["future_id0"] + config.future_vocab_size),
            *(t for t in eos if t != self.anchor_token),
        ]

    def prepare(self, data: dict[str, Any]) -> Prompt:
        prepared = prepare_model_inputs(data, self.config, self.model.tokenizer)
        td = prepared["tokenized_data"]
        history = {k: prepared[k] for k in ("ego_history_xyz", "ego_history_rot")}
        tokens = fuse_traj_tokens(
            self.model.history_traj_tokenizer,
            self.model.future_traj_tokenizer,
            td["input_ids"],
            history,
            self.config.traj_ids,
        )
        positions, rope_delta = self.model.vlm.model.get_rope_index(
            tokens,
            mm_token_type_ids=td["mm_token_type_ids"],
            image_grid_thw=td["image_grid_thw"],
        )
        grids = [(h, w) for _, h, w in td["image_grid_thw"].tolist()]
        patches = td["pixel_values"].split([h * w for h, w in grids])
        rows = (tokens[0] == self.config.vlm_config.image_token_id).nonzero()[:, 0]
        rows = rows.split([h * w // 4 for h, w in grids])
        cameras, times = data["camera_indices"], data["absolute_timestamps"].flatten()
        order = canonical_frame_order(cameras, times)  # the order of the images in the prompt
        frames = list(zip(cameras[order].tolist(), times[order].tolist()))
        images = dict(zip(frames, patches))  # `run` finds an image by its camera and time
        for frame, x in zip(frames, patches):
            if x is not images[frame] and not torch.equal(x, images[frame]):
                raise ValueError(f"Two different images of camera {frame[0]} at time {frame[1]}")
        return Prompt(
            tokens=tokens.cuda(),
            positions=positions.cuda(),
            rope_delta=rope_delta.flatten().cuda(),
            images={
                grid: (
                    # From ordinary memory, a prediction on the Thor takes 13 ms longer.
                    torch.stack([x for x, g in zip(patches, grids) if g == grid])
                    .pin_memory()
                    .cuda(),
                    torch.stack([x for x, g in zip(rows, grids) if g == grid]).cuda(),
                    [x for x, g in zip(frames, grids) if g == grid],
                )
                for grid in dict.fromkeys(grids)
            },
            history=[x[:, -1] for x in history.values()],
        )

    def trajectory(self, action: torch.Tensor, prompt: Prompt) -> torch.Tensor:
        """The actions [B, 64, 2] as paths [B, 64, 3] in meters."""
        history = (x.expand(len(action), *x.shape[1:]) for x in prompt.history)
        return self.action_space.action_to_traj(action.float(), *history)[0]

    def reasoning_text(self, generated: list[int]) -> str:
        return extract_text_tokens(self.model.tokenizer, torch.tensor([generated]))["cot"][0]


def synthetic_sample() -> dict[str, Any]:
    """Smooth random 540x960 frames, and a car that drives straight at 8 m/s.

    Cameras 1 and 6 give 5 frames over 2 seconds, the other four 3 frames over 1 second.
    """
    short, long = [-1_000_000, -100_000, 0], [-2_000_000, -1_000_000, -500_000, -100_000, 0]
    offsets = {0: short, 1: long, 2: short, 3: short, 5: short, 6: long}
    cameras = [cam for cam, times in offsets.items() for _ in times]
    stamps = [1_700_000_000_000_000 + t for times in offsets.values() for t in times]
    low = torch.rand(len(cameras), 3, 9, 16, generator=torch.Generator().manual_seed(0))
    frames = torch.nn.functional.interpolate(low, size=(540, 960), mode="bicubic")
    xyz = torch.zeros(1, 20, 3)
    xyz[..., 0] = 8.0 * torch.arange(-19, 1) * 0.1
    return {
        "image_frames": (frames.clamp(0, 1) * 255).to(torch.uint8)[:, None],
        "camera_indices": torch.tensor(cameras),
        "absolute_timestamps": torch.tensor(stamps),
        "ego_history_xyz": xyz,
        "ego_history_rot": torch.eye(3).repeat(1, 20, 1, 1),
        "nav_text": ["Continue straight"],
    }
