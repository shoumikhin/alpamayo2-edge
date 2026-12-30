# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge as functions with fixed shapes and no state.

The functions run the modules of the loaded model and change their attention and MLPs, so load
the model again to run it in PyTorch. The caller holds the KV cache: Prefill returns all of it,
with room for the reasoning, Decode reads it and returns the keys and values of its token for
the caller to write, and Expert only reads it.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

PROMPT_LENGTH = 3328  # the prompt of the synthetic sample has 3,256 tokens
CACHE_LENGTH = PROMPT_LENGTH // 4 * 4 + 256  # with the reasoning; a multiple of 4 for `attention`


def attention(module, q, k, v, mask, scaling, new=None, cache=None, **kwargs):
    """Attention for Transformers over the new tokens and the first ``length`` cache columns.

    ``cache`` is (keys, values, length), with keys [kv_heads, head_dim, columns] and values
    [kv_heads, columns, head_dim] per layer. ``new`` collects the keys and values of the new
    tokens. TensorRT's attention layer takes all keys in one tensor, which copies the cache on
    every call. The layer is faster only for the many queries of several trajectories (the batch).
    For one trajectory, matrix products save 38 ms of a prediction with 6 tokens on an A100. Their
    softmax is written out as exp and a division, over 4 parts of the cache, so that more of the
    GPU works at the same time. This saves 8 ms more.
    """
    if new is not None:
        new.append((k.mT, v))
    if cache is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
        return o.transpose(1, 2), None
    keys, values, length = cache
    keys, values = keys[module.layer_idx], values[module.layer_idx]
    kv_heads, head_dim, columns = keys.shape
    used = torch.arange(columns, device=q.device) < length
    if len(q) > 1:  # one sequence, in which each trajectory sees the cache and itself
        owner = torch.arange(len(q), device=q.device).repeat_interleave(q.shape[2])
        mask = torch.cat((used.expand(len(owner), -1), owner[:, None] == owner), dim=-1)
        rows, k, v = (x.transpose(0, 1).flatten(1, 2)[None] for x in (q, k, v))
        k, v = torch.cat((keys.mT[None], k), dim=2), torch.cat((values[None], v), dim=2)
        o = F.scaled_dot_product_attention(
            rows, k, v, attn_mask=mask[None, None], scale=scaling, enable_gqa=True
        )
        return o[0].unflatten(1, (len(q), -1)).permute(1, 2, 0, 3), None
    rows, k, v = q.reshape(kv_heads, -1, head_dim), k[0], v[0]  # query heads that share a key head
    own = (rows @ k.mT).float()
    top = own.amax(dim=-1, keepdim=True)
    # x: how far a score lies above top, at most 46 in our tests. Sums of exp(x - 60) fit in FP32 up
    # to x = 135. A larger x counts as 135, and then the weights are wrong without an error.
    cached, own = (
        (((s - top) * scaling).clamp(max=135) - 60).exp() for s in ((rows @ keys).float(), own)
    )
    cached = (cached * used).unflatten(-1, (4, -1)).transpose(1, 2)
    o = (cached @ values.unflatten(1, (4, -1))).float().sum(dim=1) + own @ v
    total = cached.sum(dim=-1).sum(dim=1)[..., None] + own.sum(dim=-1, keepdim=True)
    return (o / total).to(v.dtype).reshape(q.shape).transpose(1, 2), None


ALL_ATTENTION_FUNCTIONS.register("caller_cache", attention)


def linear(self, x):
    """A linear layer of the MLPs. For one row, a sum is faster in TensorRT than a matrix product.

    It saves 0.35 ms per token on an A100 and 0.6 ms on a Jetson AGX Thor. In the attention and in
    lm_head, a sum is slower.
    """
    if x.shape[1] > 1:
        return F.linear(x, self.weight)
    # The row has four dimensions here. With two, TensorRT 11.4 gives wrong sums.
    return (self.weight * x[:, :, None]).sum(dim=-1).to(self.weight.dtype)  # autocast sums in FP32


class TextModel(nn.Module):
    def __init__(self, model: nn.Module, blocked_token_ids: list[int]) -> None:
        super().__init__()
        self.model = model.vlm.model.language_model
        self.model.set_attn_implementation("caller_cache")
        for layer in self.model.layers:
            for fc in (layer.mlp.fc1, layer.mlp.fc2):
                fc.forward = partial(linear, fc)
        self.lm_head = model.vlm.lm_head
        self.image_token_id = model.vlm.config.image_token_id
        blocked = torch.zeros(self.lm_head.weight.shape[0], dtype=torch.bool)
        blocked[blocked_token_ids] = True
        self.register_buffer("blocked", blocked, persistent=False)

    def next_token(self, embeds, positions, last, cache=None, free_columns=0):
        """The most likely token after row ``last``, and the keys and values of all rows."""
        new = []
        h = self.model(
            inputs_embeds=embeds, position_ids=positions, use_cache=False, cache=cache, new=new
        ).last_hidden_state
        logits = self.lm_head(h.index_select(1, last)[:, 0]).float()
        token = logits.masked_fill(self.blocked, float("-inf")).argmax(dim=-1, keepdim=True)
        keys = torch.cat([F.pad(k, (0, free_columns)) for k, _ in new])
        values = torch.cat([F.pad(v, (0, 0, 0, free_columns)) for _, v in new])
        return token, keys, values


class Prefill(TextModel):
    """The prompt, padded at the end to PROMPT_LENGTH, with the embeddings of its image rows."""

    @torch.autocast("cuda", torch.bfloat16)
    def forward(self, tokens, images, positions, length):
        is_image = (tokens == self.image_token_id).unsqueeze(-1)
        embeds = torch.where(is_image, images, self.model.embed_tokens(tokens))
        free = CACHE_LENGTH - PROMPT_LENGTH
        return self.next_token(embeds, positions, length - 1, free_columns=free)


class Decode(TextModel):
    """One reasoning token, for column ``length`` of the cache."""

    @torch.autocast("cuda", torch.bfloat16)
    def forward(self, token, length, rope_delta, keys, values):
        positions = (length + rope_delta).expand(3, 1, 1)
        embeds = self.model.embed_tokens(token)
        last = torch.zeros_like(length)
        return self.next_token(embeds, positions, last, (keys, values, length))


class Expert(nn.Module):
    """All flow-matching steps of the action expert: noise to action, both [B, 64, 2]."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.expert = model.expert
        self.expert.expert.set_attn_implementation("caller_cache")

    @torch.autocast("cuda", torch.bfloat16)
    def forward(self, x, length, rope_delta, keys, values):
        columns = torch.arange(x.shape[1], device=x.device)
        positions = (columns + length + rope_delta).expand(3, 1, -1)
        steps = self.expert.diffusion.num_inference_steps
        for step in range(steps):
            t = torch.full((len(x), 1, 1), step / steps, device=x.device)
            h = self.expert.expert(
                inputs_embeds=self.expert.action_in_proj(x, t),
                position_ids=positions,
                use_cache=False,
                cache=(keys, values, length),
            ).last_hidden_state
            x = x + self.expert.action_out_proj(h).float() / steps
        return x


class Vision(nn.Module):
    """Embeddings of images that share one patch grid: [B, H * W, 768] to [B, H * W / 4, 2048].

    The forward is written out to run the images as one batch; the model's own one loops over
    them.
    """

    def __init__(self, model: nn.Module, grid: tuple[int, int]) -> None:
        super().__init__()
        self.visual, self.projector = model.vlm.model.visual, model.vlm.model.projector
        emb = self.visual.embeddings
        table = emb.position_embedding.weight.detach()
        size = emb.position_embedding_size
        pos_embed = emb.resize_positional_embeddings(
            table.float().reshape(size, size, -1),
            torch.tensor([[1, *grid]]),
            emb.config.spatial_merge_size,
        )
        self.register_buffer("pos_embed", pos_embed.to(table.dtype), persistent=False)

    @torch.autocast("cuda", torch.bfloat16)
    def forward(self, patches):
        # FP32, so that the residual sums are too: BF16 sums in the engine move the path too far.
        h = self.visual.embeddings.patch_embedding(patches).float() + self.pos_embed
        for layer in self.visual.encoder.layers:
            attn, mlp = layer.self_attn, layer.mlp
            x = layer.layer_norm1(h)
            q, k, v = (
                proj(x).unflatten(-1, (attn.num_heads, attn.head_dim)).transpose(1, 2)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
            )
            o = F.scaled_dot_product_attention(q, k, v, scale=attn.scale)
            h = h + attn.out_proj(o.transpose(1, 2).flatten(2))
            # TensorRT computes GELU in its input type, and BF16 there moves the path too far.
            h = h + mlp.fc2(mlp.activation_fn(mlp.fc1(layer.layer_norm2(h)).float()))
        p = self.projector
        h = p.norm(self.visual.post_layernorm(h))
        return p.linear_fc2(p.act_fn(p.linear_fc1(h.reshape(len(h), -1, p.hidden_size))))
