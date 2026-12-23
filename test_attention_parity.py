"""Compare values, gradients and cached tensors across implementations on CPU."""

import pytest
import torch

import run_scratch_compare as plain
import run_scratch_tokenized_compare as tokenized
from test_cache_chunks import ARMS


@pytest.mark.parametrize("module", [plain, tokenized])
@pytest.mark.parametrize("kind", ["sba", "diff_sba"])
def test_eager_matches_sdpa_after_prefix(module, kind):
    torch.manual_seed(113)
    config = module.ScratchConfig(vocab_size=29, block_size=9, n_layer=2, n_head=2, n_embd=32)
    eager = module.ScratchLM(config, kind, sba_impl="eager")
    fast = module.ScratchLM(config, kind, sba_impl="sdpa")
    fast.load_state_dict(eager.state_dict())
    ids = torch.randint(0, config.vocab_size, (2, 9))
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    probe = torch.randn(2, 5, config.vocab_size)

    def run(model):
        def kwargs(end):
            return {"attention_mask": mask[:, :end]} if module is tokenized else {}

        _, _, past = model(ids[:, :4], use_cache=True, **kwargs(4))
        logits, _, state = model(
            ids[:, 4:], use_cache=True, past_key_values=past, **kwargs(9)
        )
        # Differentiate through both chunks, including the cached prefix.
        (logits * probe).mean().backward()
        return logits, state

    expected, baseline = run(eager)
    actual, cached = run(fast)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(cached, baseline, rtol=2e-5, atol=2e-6)
    for name, parameter in fast.named_parameters():
        reference = eager.get_parameter(name).grad
        assert reference is not None and parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference, rtol=2e-4, atol=2e-7, msg=name)


@pytest.mark.parametrize("kind,implementation", ARMS)
@torch.no_grad()
def test_future_and_padding_cannot_change_visible_logits(kind, implementation):
    torch.manual_seed(293)
    config = tokenized.ScratchConfig(vocab_size=27, block_size=9, n_layer=2, n_head=2, n_embd=32)
    model = tokenized.ScratchLM(config, kind, sba_impl=implementation).eval()
    ids = torch.randint(0, config.vocab_size, (2, 9))
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    mask[1, 1] = 0
    before, _ = model(ids, attention_mask=mask)
    changed = ids.clone()
    changed[mask == 0] = (ids[mask == 0] + 5) % config.vocab_size
    changed[:, 7:] = (ids[:, 7:] + 7) % config.vocab_size
    after, _ = model(changed, attention_mask=mask)
    torch.testing.assert_close(before[:, 2:7], after[:, 2:7], rtol=2e-5, atol=2e-6)
    _, _, past = model(ids[:, :4], attention_mask=mask[:, :4], use_cache=True)
    with pytest.raises(ValueError, match="cached and new keys"):
        model(ids[:, 4:], attention_mask=mask[:, 4:], past_key_values=past)
