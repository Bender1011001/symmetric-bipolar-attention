"""Cached decoding with tokenized inputs, including a padded prompt."""

import pytest
import torch

from run_scratch_tokenized_compare import ScratchConfig, ScratchLM
from test_cache_chunks import ARMS


@pytest.mark.parametrize("attention,implementation", ARMS)
@pytest.mark.parametrize("padding", [False, True])
@torch.no_grad()
def test_resume_tokenized_input(attention, implementation, padding):
    torch.manual_seed(204)
    cfg = ScratchConfig(vocab_size=19, block_size=11, n_layer=2, n_head=2, n_embd=32)
    model = ScratchLM(cfg, attention, sba_impl=implementation).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 11))
    mask = None
    if padding:
        mask = torch.ones_like(ids)
        mask[0, :2] = 0
    expected, _ = model(ids, attention_mask=mask)
    cache = None
    for start, end in [(0, 5), (5, 9), (9, 10), (10, 11)]:
        prefix_mask = mask[:, :end] if mask is not None else None
        got, _, cache = model(ids[:, start:end], attention_mask=prefix_mask,
                              past_key_values=cache, use_cache=True)
        torch.testing.assert_close(got, expected[:, start:end], rtol=2e-5, atol=2e-6)
        if end == 5:
            suffix, _ = model(ids[:, end:], attention_mask=mask,
                              past_key_values=cache, use_cache=False)
            torch.testing.assert_close(suffix, expected[:, end:], rtol=2e-5, atol=2e-6)
