"""Task and saved-result invariants, independent of any accuracy target."""

import json
from pathlib import Path

import pytest
import torch

from copy_task import ALPHABET, BATCH, LENGTH, TEST, examples, score
from experiments.summary import copy_totals


def test_no_repeat_or_train_test_overlap():
    inputs, answers = examples(2, 256)
    assert answers.shape == (TEST + 256 * BATCH, LENGTH)
    assert len(set(map(tuple, answers.tolist()))) == len(answers)
    assert torch.equal(inputs[:, :LENGTH], answers)
    assert torch.all(inputs[:, LENGTH] == ALPHABET)
    assert torch.equal(inputs[:, LENGTH + 1 :], answers[:, :-1])


def test_predictions_start_at_separator():
    inputs, targets = examples(4, 1)
    logits = torch.zeros(len(inputs), 2 * LENGTH, ALPHABET + 1)
    logits[:, LENGTH:].scatter_(-1, targets[..., None], 20)
    values, loss = score(lambda _: (logits, None), inputs, targets)
    assert loss.item() < 1e-5
    assert torch.equal(values.argmax(-1), targets)


@pytest.mark.parametrize("problem", ["step", "seed", "tokens", "loss"])
def test_invalid_evidence_fails(problem):
    saved = Path(__file__).parent / "experiments" / "copy_cpu.json"
    data = json.loads(saved.read_text(encoding="utf-8"))
    record = data["pairs"][0]["sba"][-1]
    if problem == "step":
        record["step"] += 1
    elif problem == "seed":
        data["pairs"][0]["seed"] = 1
    elif problem == "tokens":
        record.update(tokens_correct=1, strings_correct=2)
    else:
        record["mean_token_loss"] = float("nan")
    with pytest.raises(ValueError):
        copy_totals(data)
