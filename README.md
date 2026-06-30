# Efficient Edge-aware Attention Network for Graph Generation

Reference implementation for the edge-aware graph transformer based on
PyTorch's `flex_attention`, used in "Efficient Edge-Aware Attention Network for Graph Generation".

The repository contains three graph-transformer variants:

- **`original`** — the dense edge-aware baseline (`GraphTransformer` in
  `model/transformer_model.py`). Computes the edge update with an explicit
  bilinear `Q⊙K` path over `(bs, n, n, n_head, df)`.
- **`singlepass`** — `GraphTransformerFlexAttSinglePass` in
  `model/transformer_model_flexatt_singlepass.py`. V-augmented single-pass
  `flex_attention`: folds the `weighted_V` and `attn_map` computations into one
  kernel call by concatenating the identity to the value matrix
  (`V_aug = [V | I]`).
- **`doublepass`** — `GraphTransformerFlexAttDoublePass` in
  `model/transformer_model_flexatt_doublepass.py`. Two-path `flex_attention`
  with an explicit `Q@Kᵀ` edge path and a softmax-normalized edge update,
  mathematically equivalent to the single-pass variant but with lighter SRAM
  pressure on large graphs.

Per-variant hyperparameters live in `conf/` (`flexattgt_singlepass.yaml`,
`flexattgt_doublepass.yaml`, `original.yaml`, `original_memmatched.yaml`).

## Layout

```
model/        graph transformer implementations
conf/         model hyperparameter configs
src/          PlaceHolder helper
flow_matching/   standalone masking helper
models/       standalone Xtoy / Etoy / masked_softmax / RotaryEmbedding stub
benchmark_throughput.py   self-contained throughput & memory benchmark
run_main_benchmark.sh     main-figure benchmark wrapper (planar / tree / sbm)
run_large_graph_benchmark.sh   appendix benchmark wrapper (~500-node graphs)
```

The `src/`, `flow_matching/`, and `models/` packages are minimal standalone
shims containing only the helpers the model files import, so the
implementations run without the full training pipeline.

## Benchmarking throughput and memory

`benchmark_throughput.py` measures forward-only and forward+backward
samples/sec and peak GPU memory for any of the three variants on synthetic
batches of a chosen graph size `n` and batch size. It builds each
`GraphTransformer` directly from its config and drives it with synthetic
random batches, mirroring the methodology used for the paper's throughput
figure without requiring the dataset / Hydra / flow-matching pipeline.

```bash
# Single run
python benchmark_throughput.py --model singlepass --n 64 --batch-size 32 \
    --warmup 50 --measure 200 --flex-block-size 64

python benchmark_throughput.py --model doublepass --n 500 --batch-size 2 \
    --warmup 50 --measure 200 --flex-block-size 128 --dtype bfloat16
```

Key options: `--model {original,singlepass,doublepass}`, `--n` (nodes),
`--batch-size`, `--warmup`, `--measure`, `--flex-block-size` (ignored for
`original`), `--dtype {float32,bfloat16}`,
`--node-types`/`--edge-types`/`--rrwp-steps`/`--y-dim` (raw input feature
dims; the `rrwp` extra features add `rrwp_steps` to both X and E).

The two wrappers reproduce the paper's benchmark sweeps and write a markdown
table to `benchmark_results.md` / `benchmark_results_sbm500.md`:

```bash
# Main figure: planar / tree / sbm profiles (≈64 nodes, batch 32)
./run_main_benchmark.sh

# Appendix single-pass vs double-pass comparison on ≈500-node graphs
./run_large_graph_benchmark.sh
```

The synthetic graph sizes and batch sizes in the wrappers are stand-ins for the
real datasets; edit the `N`/`BS`/`FLEX_BLOCK_SIZE` values at the
top of each script to match a different setup.

## Requirements

- PyTorch with `flex_attention` support (PyTorch ≥ 2.5) and a CUDA GPU.
- `pyyaml` for config parsing.

## Citation
Please use:
```
@inproceedings{
jung2026efficient,
title={Efficient Edge-aware Attention Network for Graph Generation},
author={Vincent Jung and Alba Carballo-Castro and Yiming QIN and Lonneke van der Plas and Pascal Frossard},
booktitle={ICML 2026 Workshop on Structured Probabilistic Inference {\&} Generative Modeling},
year={2026},
url={https://openreview.net/forum?id=zJf5SIq74D}
}
```
