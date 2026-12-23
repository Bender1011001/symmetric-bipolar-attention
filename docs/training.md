# Optional tokenized training on CUDA

The [CPU copying experiment](../README.md) works without external datasets. This larger experiment needs a CUDA-capable PyTorch installation, Transformers, Datasets, access to the selected datasets and the GPT-2 tokenizer, and sufficient space for the generated data and checkpoints. Review the source licenses and compute requirements before starting. The following configuration is a recipe. There is no archived accuracy or speed claim for it.

Run from the repository root.

```sh
python -m pip install transformers datasets numpy
python build_open_reason_code_mix.py --output data/open_reason_code_mix.jsonl
```

The [builder](../build_open_reason_code_mix.py) selects reasoning and code examples. Inspect its manifest, input split sizes and source limits before comparing runs. Keep the same generated file, seed and evaluation settings for both models.

```sh
python run_scratch_tokenized_compare.py \
    --output-dir results/tokenized \
    --data-files data/open_reason_code_mix.jsonl \
    --seed 42 \
    --train-limit-per-file 135000 \
    --eval-limit-per-file 4000 \
    --n-layer 12 --n-head 12 --n-embd 768 \
    --block-size 1024 --batch-size 16 --grad-accum-steps 4 \
    --steps 15000 --warmup-steps 1000 \
    --lr 6e-4 --weight-decay 0.01 \
    --dtype bf16 --arms both --sba-impl sdpa \
    --save-checkpoints --checkpoint-every 3000
```

The [runner](../run_scratch_tokenized_compare.py) trains softmax and SBA sequentially. Look for `config.json`, `comparison.json` and each arm's `result.json` under `results/tokenized/`. Each result lists the actual saved checkpoint paths. For example, the final SBA checkpoint for the configuration above is `results/tokenized/sba/checkpoints/sba_step015000_12l_12h_768d.pt`. Use a fresh output directory for each new comparison.

The [task evaluator](../evaluate_scratch_tokenized_checkpoint.py) has separate task and data requirements. Some code tasks can execute generated programs. Use an isolated disposable environment for those. The [conversion study](../CONVERSION_NEGATIVE_RESULT.md) uses a different model and evaluation.
