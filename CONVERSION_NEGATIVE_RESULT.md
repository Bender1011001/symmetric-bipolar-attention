# Pretrained conversion lost accuracy

The goal was to change the attention rule of an existing `google/gemma-4-E4B` model while preserving its language capabilities. The experiments froze the base weights and trained low-rank adapters. The saved bridge checkpoint falls short of the original model on the available quick evaluation.

| Model | Correct | Accuracy | Record |
|---|---:|---:|---|
| Original | 203 / 285 | 71.2% | [Subject counts](sba_math_handoff/mmlu_base_final_quick.json) |
| Converted, distillation bridge at step 5,000 | 171 / 285 | 60.0% | [Subject counts](sba_math_handoff/mmlu_b200_final_quick.json) |

The converted model scored lower in 28 subjects, tied in 24 and scored higher in five. Both reports contain the same 57 subject names and only five questions per subject. A single answer moves the subject score by 20 percentage points. These are small samples of MMLU.

Run `python experiments/summary.py --json` from the repository root to recompute the totals, validate the reported accuracies and compare subjects. The files omit individual predictions and question identifiers. They cannot establish that the runs used identical items, support an item-level paired test or reproduce the checkpoint. The [evaluation code](evaluate_mmlu.py) is included.

## Experiments and interpretation

The scripts cover [direct adapter training](run_lora_conversion.py), a [gradual transition from softmax](run_homotopy_conversion.py), [progressive conversion](run_progressive_conversion.py) and [two-teacher distillation](run_dual_teacher_conversion.py). The counts above belong to one comparison. They cannot rank all variants.

Separate notes reported 71/300 for an explicit-chain-of-thought experiment and 0/6 on a small held-out task run. Neither result has a matching per-item record here. Their evaluation sets differ from the 285-question sample, so they are excluded from the table.

One possible explanation is that the model learned to associate negative weights with the positions of template markers such as `<INHIBIT>`. The saved accuracy summaries cannot test that explanation. A useful follow-up would move or omit the markers while holding the question, answer and scoring rule fixed, and retain item-level predictions for both models.

[Return to the from-scratch CPU experiment](README.md)
