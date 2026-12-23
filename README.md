# Symmetric Bipolar Attention

Can a Transformer learn to copy a sequence if attention can subtract a value as well as add it? This repository compares signed attention (SBA) with softmax in PyTorch. It includes a direct implementation, an equivalent construction using scaled dot-product attention (SDPA), and a differential variant.

**Softmax learned the copy task earlier.** After 64 updates it reproduced 2,001 of 2,048 held-out strings exactly. SBA reproduced 84. Softmax led on all eight seeds at that checkpoint. Both models reached 2,048 by step 256.

![Exact-match rate at 0, 32, 64, 128 and 256 updates. Softmax leads at steps 64 and 128, with both methods at 100 percent by 256.](experiments/copy.svg)

## Reproduce the comparison

The [saved counts and losses](experiments/copy_cpu.json) can be checked with just Python 3.11. Run from the repository root.

```sh
python experiments/summary.py
```

To run the models, use a fresh environment. The CPU experiment generates all data locally. It needs no model downloads.

```sh
python -m pip install torch numpy pytest
python -m pytest -q -c cpu-tests.ini
python copy_task.py --smoke
python copy_task.py
```

Use `python copy_task.py --json` for all pairs and losses. The saved run used PyTorch 2.16.0+cpu and two CPU threads. Exact counts may vary across platforms or library versions. CI checks the saved records and trains one pair for two updates.

### What counts as a copy?

For each seed, [the experiment](copy_task.py) samples 8,448 distinct strings of length eight from a 16-symbol alphabet. It sets aside 256 for testing. The model sees a string, a separator, and the first seven symbols of the answer. It predicts the answer one symbol at a time from the separator onward. Each prediction uses the correct preceding tokens. A string counts only when all eight predictions are correct.

The paired models start from identical weights and see identical batches. Each has two layers, three heads and width 48. Both use AdamW with learning rate 0.002, batch size 32 and zero dropout. At step 128, six pairs tied and softmax led on the other two. The chart connects five measurements. This small, fixed-length task cannot tell us how the methods compare on language modeling or at equal compute.

## How signed attention works

For visible keys, the weight on key `j` is

$$
A_{ij} = \frac{\sinh S_{ij}}{\sum_k \cosh S_{ik}}.
$$

Because $|\sinh x| \leq \cosh x$, the sum of absolute weights in each row is at most one. To implement the same weighted sum with SDPA, pair every key and value $(k,v)$ with $(-k,-v)$ and repeat the visibility mask. The positive and negative terms share a denominator. This doubles the working key sequence for SBA. Cached SBA keys retain their original size.

| Question | Code and evidence |
|---|---|
| Do direct and SDPA implementations agree? | [Logits, gradients and cache tests](test_attention_parity.py) |
| Can a cached prompt resume in arbitrary chunks? | [Position and mask rules](cache_layout.py) · [Chunked decoding](test_cache_chunks.py) · [Padded prompts](test_tokenized_cache.py) |
| Can a pretrained model be converted? | [Negative result on a small MMLU sample](CONVERSION_NEGATIVE_RESULT.md) |
| How can I run a longer experiment? | [Optional CUDA workflow](docs/training.md) · [Tokenized model](run_scratch_tokenized_compare.py) |

The CPU checks cover the two small Transformer runners. The conversion scripts and custom GPU kernel experiments have separate dependencies and are outside that test suite.

[MIT license](LICENSE)
