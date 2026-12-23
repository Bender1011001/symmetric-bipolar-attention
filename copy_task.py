"""Matched CPU comparison of two attention rules on generated eight-symbol copying."""

import argparse
from dataclasses import asdict
import json
import random

import torch
from torch.nn import functional as F

from run_scratch_compare import ScratchConfig, ScratchLM

LENGTH = 8
ALPHABET = 16
BATCH = 32
TEST = 256
SEEDS = list(range(8))
CHECKPOINTS = (0, 32, 64, 128, 256)
CONFIG = ScratchConfig(vocab_size=ALPHABET + 1, block_size=2 * LENGTH,
                       n_embd=48, n_head=3, n_layer=2, dropout=0.0)


def examples(seed, steps):
    # Sample without replacement. A test string never appears in a training batch.
    rng = random.Random(1000 + seed)
    unique = rng.sample(range(ALPHABET ** LENGTH), TEST + steps * BATCH)
    values = torch.tensor(unique, dtype=torch.long)
    places = ALPHABET ** torch.arange(LENGTH - 1, -1, -1)
    symbols = values[:, None].div(places, rounding_mode="floor").remainder(ALPHABET)
    separator = torch.full((len(values), 1), ALPHABET, dtype=torch.long)
    inputs = torch.cat([symbols, separator, symbols[:, :-1]], dim=1)
    return inputs, symbols


def score(model, inputs, symbols):
    """Predict only the suffix. The first prediction is made at the separator."""
    logits, _ = model(inputs)
    logits = logits[:, LENGTH:]
    loss = F.cross_entropy(logits.reshape(-1, ALPHABET + 1), symbols.reshape(-1))
    return logits, loss


@torch.no_grad()
def evaluate(model, inputs, symbols, step):
    model.eval()
    logits, loss = score(model, inputs[:TEST], symbols[:TEST])
    correct = logits.argmax(dim=-1).eq(symbols[:TEST])
    model.train()
    return {"step": step, "mean_token_loss": loss.item(),
            "tokens_correct": correct.sum().item(),
            "strings_correct": correct.all(dim=1).sum().item()}


def pair(seed, checkpoints):
    inputs, symbols = examples(seed, checkpoints[-1])
    torch.manual_seed(seed)
    base = ScratchLM(CONFIG, "softmax")
    signed = ScratchLM(CONFIG, "sba", sba_impl="sdpa")
    signed.load_state_dict(base.state_dict(), strict=True)
    row = {"seed": seed}
    for name, model in (("softmax", base), ("sba", signed)):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        row[name] = [evaluate(model, inputs, symbols, 0)]
        for step in range(1, checkpoints[-1] + 1):
            lo = TEST + (step - 1) * BATCH
            batch = slice(lo, lo + BATCH)
            optimizer.zero_grad(set_to_none=True)
            _, loss = score(model, inputs[batch], symbols[batch])
            loss.backward()
            optimizer.step()
            if step in checkpoints:
                row[name].append(evaluate(model, inputs, symbols, step))
    return row


def run(smoke=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seeds, checkpoints = ([0], (0, 2)) if smoke else (SEEDS, CHECKPOINTS)
    return {
        "task": "copy eight symbols after a separator",
        "smoke": smoke,
        "torch": str(torch.__version__),
        "device": "cpu",
        "dtype": "float32",
        "config": asdict(CONFIG),
        "batch_size": BATCH,
        "test_strings_per_seed": TEST,
        "checkpoints": list(checkpoints),
        "optimizer": {"name": "AdamW", "lr": 0.002, "weight_decay": 0.01},
        "pairs": [pair(seed, checkpoints) for seed in seeds],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="one pair, two updates, for setup checks")
    parser.add_argument("--json", action="store_true", help="print all per-seed counts and losses")
    args = parser.parse_args()
    result = run(args.smoke)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    runs = result["pairs"]
    print("CPU smoke test" if args.smoke else "CPU copying experiment")
    print(f"{len(runs)} seeds, {len(runs) * TEST} held-out strings per condition")
    print("step   exact softmax   exact SBA")
    for i, step in enumerate(result["checkpoints"]):
        hits = [sum(r[arm][i]["strings_correct"] for r in runs) for arm in ("softmax", "sba")]
        print(f"{step:4} {hits[0]:15} {hits[1]:11}")
    print("Use --json for per-seed losses, token counts and configuration.")


if __name__ == "__main__":
    main()
