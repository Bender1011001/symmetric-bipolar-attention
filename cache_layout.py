"""Shared position and causal-mask rules for the two small Transformer runners."""

import torch


def positions_for_chunk(input_ids, past_key_values, layer_count, block_size, position_ids):
    prefix = 0
    if past_key_values is not None:
        if len(past_key_values) != layer_count:
            raise ValueError("Provide one cached key/value pair per layer")
        prefix = past_key_values[0][0].size(-2)
        if any(k.size(-2) != prefix or v.size(-2) != prefix for k, v in past_key_values):
            raise ValueError("Cache lengths must agree across keys, values and layers")
    end = prefix + input_ids.size(1)
    if end > block_size:
        raise ValueError(f"Cached and new tokens ({end}) exceed block size {block_size}")
    if position_ids is not None:
        return position_ids
    return torch.arange(prefix, end, device=input_ids.device).unsqueeze(0)


def mask_for_chunk(causal_mask, prefix, length):
    """Select query rows after the prefix, including all earlier key columns."""
    end = prefix + length
    if end > causal_mask.size(-1):
        raise ValueError(f"Cached and new tokens ({end}) exceed the block size")
    return causal_mask[:, :, prefix:end, :end]
