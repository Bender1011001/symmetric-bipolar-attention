"""Cache a prefix, then resume with arbitrary chunks using the same causal context."""

import pytest
import torch

from run_scratch_compare import ScratchConfig, ScratchLM

ARMS = [
    ("softmax", "sdpa"),
    ("sba", "eager"),
    ("sba", "sdpa"),
    ("diff_sba", "eager"),
    ("diff_sba", "sdpa"),
]


def tiny_model(attention, implementation):
    torch.manual_seed(91)
    config = ScratchConfig(vocab_size=31, block_size=13, n_layer=2, n_head=2, n_embd=32)
    model = ScratchLM(config, attention, sba_impl=implementation).eval()
    return model, torch.randint(0, config.vocab_size, (2, config.block_size))


@pytest.mark.parametrize("attention,implementation", ARMS)
@pytest.mark.parametrize("chunks", [(1,) * 13, (4, 3, 6), (8, 1, 2, 2)])
@torch.no_grad()
def test_resume_matches_full_pass(attention, implementation, chunks):
    model, tokens = tiny_model(attention, implementation)
    expected, _ = model(tokens)
    cache, consumed = None, 0
    for chunk in tokens.split(chunks, dim=1):
        scores, _, cache = model(chunk, past_key_values=cache, use_cache=True)
        end = consumed + chunk.shape[1]
        torch.testing.assert_close(scores, expected[:, consumed:end], atol=2e-6, rtol=2e-5)
        for key, value in cache:
            assert key.size(-2) == value.size(-2) == end
        consumed = end


@pytest.mark.parametrize("attention,implementation", ARMS)
@torch.no_grad()
def test_consume_cache_without_returning_it(attention, implementation):
    model, tokens = tiny_model(attention, implementation)
    _, _, prefix = model(tokens[:, :6], use_cache=True)
    expected, _ = model(tokens)
    scores, _ = model(tokens[:, 6:], past_key_values=prefix, use_cache=False)
    torch.testing.assert_close(scores, expected[:, 6:], atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_invalid_cache_shapes_have_actionable_errors():
    model, tokens = tiny_model("sba", "sdpa")
    _, _, cache = model(tokens[:, :5], use_cache=True)
    with pytest.raises(ValueError, match="block size"):
        model(tokens, past_key_values=cache)
    with pytest.raises(ValueError, match="per layer"):
        model(tokens[:, :1], past_key_values=cache[:-1])
    key, value = cache[0]
    uneven = [(key, value[:, :, :-1]), *cache[1:]]
    with pytest.raises(ValueError, match="lengths"):
        model(tokens[:, :1], past_key_values=uneven)
