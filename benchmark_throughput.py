"""Self-contained throughput & memory benchmark for the graph transformers.

This measures the following quantities:
- Forward-only samples/sec
- Forward+backward samples/sec
- Peak GPU memory

It drives the `GraphTransformer` modules directly with synthetic batches of a
chosen graph size `n` and batch size.

Usage (from the repository root):

  python benchmark_throughput.py --model singlepass --n 64 --batch-size 32 \
      --warmup 50 --measure 200 --flex-block-size 64

  python benchmark_throughput.py --model doublepass --n 500 --batch-size 2 \
      --warmup 50 --measure 200 --flex-block-size 128 --dtype bfloat16

Models: `original` (baseline dense edge-aware transformer), `singlepass`
(V-augmented single-pass flex_attention), `doublepass` (two-path flex_attention
with softmax E update).
"""

import argparse
import importlib.util
import os
import sys
import time

# Make the repository root importable so the model files can resolve
# `from src import utils`, `from flow_matching import flow_matching_utils`,
# and `from models.layers import ...` against the standalone shim packages.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import yaml

# Keep torch._dynamo from recompiling mid-benchmark; flex_attention +
# create_block_mask can otherwise trip the recompile limit.
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.cache_size_limit = 512


MODEL_FILES = {
    "original": "model/transformer_model.py",
    "singlepass": "model/transformer_model_flexatt_singlepass.py",
    "doublepass": "model/transformer_model_flexatt_doublepass.py",
}
MODEL_CONFIGS = {
    "original": "conf/original.yaml",
    "singlepass": "conf/flexattgt_singlepass.yaml",
    "doublepass": "conf/flexattgt_doublepass.yaml",
}
MODEL_CLASS_NAMES = {
    "original": "GraphTransformer",
    "singlepass": "GraphTransformerFlexAttSinglePass",
    "doublepass": "GraphTransformerFlexAttDoublePass",
}


def load_module(model_name):
    path = os.path.join(_REPO_ROOT, MODEL_FILES[model_name])
    spec = importlib.util.spec_from_file_location(
        f"bench_model_{model_name}", path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_model(model_name, args):
    module = load_module(model_name)
    cls = getattr(module, MODEL_CLASS_NAMES[model_name])

    with open(os.path.join(_REPO_ROOT, MODEL_CONFIGS[model_name])) as f:
        cfg = yaml.safe_load(f)

    rrwp_steps = int(cfg.get("rrwp_steps", args.rrwp_steps))
    node_types = args.node_types
    edge_types = args.edge_types
    # input_dims follow the training pipeline: raw feature dims + extra features
    # (rrwp adds `rrwp_steps` to both X and E). `y` already includes the +1
    # time-conditioning channel consumed by `timestep_embedding`.
    input_dims = {
        "X": node_types + rrwp_steps,
        "E": edge_types + rrwp_steps,
        "y": args.y_dim,
    }
    output_dims = {"X": node_types, "E": edge_types, "y": 0}

    hidden_mlp_dims = cfg["hidden_mlp_dims"]
    hidden_dims = cfg["hidden_dims"]
    n_layers = cfg["n_layers"]

    common = dict(
        n_layers=n_layers,
        input_dims=input_dims,
        hidden_mlp_dims=hidden_mlp_dims,
        hidden_dims=hidden_dims,
        output_dims=output_dims,
        act_fn_in=nn.ReLU(),
        act_fn_out=nn.ReLU(),
        rope=False,
        max_n=0,
    )
    if model_name == "original":
        model = cls(**common)
    else:
        flex_cfg = dict(cfg.get("flex", {}))
        # The config uses `${dataset.flex_block_size}` interpolation; override
        # it with an explicit block size for the synthetic benchmark.
        flex_cfg["block_size"] = args.flex_block_size
        model = cls(
            **common,
            edge_update_type=cfg.get("edge_update_type", "original"),
            flex_cfg=flex_cfg,
        )
    return module, model


def make_batch(args, device, dtype):
    """Synthetic fully-populated graph batch (all `n` nodes valid)."""
    bs, n = args.batch_size, args.n
    node_mask = torch.ones(bs, n, device=device, dtype=dtype)
    return node_mask


def make_inputs(node_mask, input_dims, device, dtype):
    bs, n = node_mask.shape
    X = torch.randn(bs, n, input_dims["X"], device=device, dtype=dtype)
    E = torch.randn(bs, n, n, input_dims["E"], device=device, dtype=dtype)
    y = torch.randn(bs, input_dims["y"], device=device, dtype=dtype)
    # The models treat y[:, -1] as the diffusion timestep.
    y[:, -1] = torch.rand(bs, device=device, dtype=dtype)
    return X, E, y, node_mask


def sync_and_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def reset_peak_mem(device):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_mb(device):
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / 1024 ** 2
    return 0.0


def run_forward_backward(model, optimizer, input_dims, args, device, dtype):
    model.train()
    print(f"\n{'=' * 60}")
    print(f"  FORWARD + BACKWARD  (warmup={args.warmup}, measure={args.measure})")
    print(f"{'=' * 60}")

    total_samples = 0

    print(f"  Warming up ({args.warmup} steps)...")
    for step in range(args.warmup):
        optimizer.zero_grad(set_to_none=True)
        node_mask = make_batch(args, device, dtype)
        X, E, y, node_mask = make_inputs(node_mask, input_dims, device, dtype)
        out = model.forward(X, E, y, node_mask)
        loss = out.X.float().sum() + out.E.float().sum() + out.y.float().sum()
        loss.backward()
        optimizer.step()
    reset_peak_mem(device)

    print(f"  Measuring ({args.measure} steps)...")
    t0 = sync_and_time()
    for step in range(args.measure):
        optimizer.zero_grad(set_to_none=True)
        node_mask = make_batch(args, device, dtype)
        X, E, y, node_mask = make_inputs(node_mask, input_dims, device, dtype)
        out = model.forward(X, E, y, node_mask)
        loss = out.X.float().sum() + out.E.float().sum() + out.y.float().sum()
        loss.backward()
        optimizer.step()
        total_samples += args.batch_size
    t1 = sync_and_time()

    elapsed = t1 - t0
    mem = peak_mem_mb(device)
    sps = total_samples / elapsed
    print(f"\n  Results (forward + backward):")
    print(f"    Total samples  : {total_samples}")
    print(f"    Elapsed        : {elapsed:.3f} s")
    print(f"    Samples/sec    : {sps:.1f}")
    print(f"    Peak GPU mem   : {mem:.1f} MB")
    return {"mode": "fwd_bwd", "samples_per_sec": sps, "peak_mem_mb": mem}


def run_forward_only(model, input_dims, args, device, dtype):
    model.eval()
    print(f"\n{'=' * 60}")
    print(f"  FORWARD-ONLY  (warmup={args.warmup}, measure={args.measure})")
    print(f"{'=' * 60}")

    total_samples = 0

    print(f"  Warming up ({args.warmup} steps)...")
    with torch.no_grad():
        for step in range(args.warmup):
            node_mask = make_batch(args, device, dtype)
            X, E, y, node_mask = make_inputs(node_mask, input_dims, device, dtype)
            _ = model.forward(X, E, y, node_mask)
    reset_peak_mem(device)

    print(f"  Measuring ({args.measure} steps)...")
    t0 = sync_and_time()
    with torch.no_grad():
        for step in range(args.measure):
            node_mask = make_batch(args, device, dtype)
            X, E, y, node_mask = make_inputs(node_mask, input_dims, device, dtype)
            _ = model.forward(X, E, y, node_mask)
            total_samples += args.batch_size
    t1 = sync_and_time()

    elapsed = t1 - t0
    mem = peak_mem_mb(device)
    sps = total_samples / elapsed
    print(f"\n  Results (forward only):")
    print(f"    Total samples  : {total_samples}")
    print(f"    Elapsed        : {elapsed:.3f} s")
    print(f"    Samples/sec    : {sps:.1f}")
    print(f"    Peak GPU mem   : {mem:.1f} MB")
    return {"mode": "forward_only", "samples_per_sec": sps, "peak_mem_mb": mem}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODEL_FILES), required=True)
    parser.add_argument("--n", type=int, default=64, help="number of nodes per graph")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measure", type=int, default=200)
    parser.add_argument("--flex-block-size", type=int, default=64,
                        help="block size for flex_attention (ignored for --model original)")
    parser.add_argument("--node-types", type=int, default=1, help="raw node-feature dimension")
    parser.add_argument("--edge-types", type=int, default=2, help="raw edge-feature dimension")
    parser.add_argument("--rrwp-steps", type=int, default=12,
                        help="rrwp extra-feature length (fallback if config has no rrwp_steps)")
    parser.add_argument("--y-dim", type=int, default=5,
                        help="global feature dim incl. +1 time channel consumed by the model")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cuda")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    print(f"\n{'=' * 60}")
    print(f"  Throughput Benchmark (synthetic)")
    print(f"  Device       : {device}")
    print(f"  Model        : {args.model}")
    print(f"  Nodes (n)    : {args.n}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Dtype        : {dtype}")
    print(f"  Warmup steps : {args.warmup}")
    print(f"  Measure steps: {args.measure}")
    if args.model != "original":
        print(f"  Flex block   : {args.flex_block_size}")
    print(f"{'=' * 60}\n")

    module, model = build_model(args.model, args)
    model = model.to(device=device, dtype=dtype)

    # Reconstruct input_dims (must match what build_model used).
    with open(os.path.join(_REPO_ROOT, MODEL_CONFIGS[args.model])) as f:
        cfg = yaml.safe_load(f)
    rrwp_steps = int(cfg.get("rrwp_steps", args.rrwp_steps))
    input_dims = {
        "X": args.node_types + rrwp_steps,
        "E": args.edge_types + rrwp_steps,
        "y": args.y_dim,
    }

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, amsgrad=True, weight_decay=args.weight_decay
    )

    # Forward+backward FIRST so torch.compile traces flex_attention with
    # backward support, then reset the dynamo cache + the compiled flex kernel
    # so the forward-only pass recompiles cleanly under no_grad.
    fwdbwd = run_forward_backward(model, optimizer, input_dims, args, device, dtype)

    torch._dynamo.reset()
    if hasattr(module, "_compiled_flex_attention"):
        module._compiled_flex_attention = None

    fwd = run_forward_only(model, input_dims, args, device, dtype)

    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Mode':<25} {'Samples/sec':>14} {'Peak mem (MB)':>15}")
    print(f"  {'-' * 54}")
    for r in [fwd, fwdbwd]:
        print(f"  {r['mode']:<25} {r['samples_per_sec']:>14.1f} {r['peak_mem_mb']:>15.1f}")
    overhead = (fwd["samples_per_sec"] / fwdbwd["samples_per_sec"] - 1) * 100
    extra_mem = fwdbwd["peak_mem_mb"] - fwd["peak_mem_mb"]
    print(f"\n  Backward overhead : {overhead:+.1f}% slower throughput")
    print(f"  Extra mem (bwd)   : {extra_mem:+.1f} MB")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
