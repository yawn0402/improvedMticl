"""Evaluate prior selection on saved MT-ICL logistic draws, without retraining."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from data.logistic_helpers import PRIOR_TOKEN_X, TARGET_TOKEN_X, Y_PADDING
from models.multi_task_implicit_model import MultiTaskImplicitInContextLearner

DEFAULT_DATA = Path("results/verify_epoch26/normal_prior/wmean4_ctx20_60draws_100queries_seed0")
DEFAULT_CKPT = Path("checkpoints/multi_task_implicit_learner_logistic_gpt_best_config_d128h8B4096_normal_prior_optuna/best-model-epoch=26-val_loss=0.22.ckpt")


def select(method, x, y, ctx, k, permutation):
    if method == "none":
        return torch.empty(0, dtype=torch.long)
    if method == "all":
        return torch.arange(len(x))
    if method == "random":
        return permutation[:k].sort().values
    features = (x * (2 * y - 1)).mean(1)
    target = (ctx[0] * (2 * ctx[1] - 1)).mean(0)
    similarity = F.cosine_similarity(features, target)
    center = features.quantile(0.5, dim=0)
    distance = (features - center).norm(dim=1)
    if method == "median":
        score = -distance
    elif method == "hybrid":
        # Equal contribution of target agreement and centrality, in rank units.
        score = similarity.argsort().argsort() - distance.argsort().argsort()
    else:
        score = similarity
    # Keep original task order to isolate the effect of selection.
    return score.argsort(descending=True, stable=True)[:k].sort().values


def pack(x, y, ctx, ids):
    px, py = x[ids], y[ids]
    px = F.pad(px, (0, 0, 1, 0), value=PRIOR_TOKEN_X).flatten(0, 1)
    py = F.pad(py, (0, 0, 1, 0), value=Y_PADDING).flatten(0, 1)
    return (torch.cat([px, F.pad(ctx[0], (0, 0, 1, 0), value=TARGET_TOKEN_X)]),
            torch.cat([py, F.pad(ctx[1], (0, 0, 1, 0), value=Y_PADDING)]))


def shared_logits(model, x, y, query):
    """Compute the causal prefix once. Each independent query sees only it and itself."""
    n, m = len(x), len(query)
    shifted = torch.cat([y.new_full((1, 1), Y_PADDING), y[:-1], y[-1:].expand(m, 1)])
    inputs = torch.cat([torch.cat([x, query]), shifted], dim=1)
    h = model.input_proj(inputs[None]) * math.sqrt(model.hparams.d_model)
    mask = F.pad(torch.eye(m, dtype=torch.bool, device=x.device), (n, 0), value=True)
    for block in model.transformer_blocks:
        att = block.attn
        q, k, v = [t.view(1, n + m, att.n_head, att.head_dim).transpose(1, 2)
                   for t in att.c_attn(block.ln_1(h)).chunk(3, -1)]

        def rotate(t):
            prefix = att.rope.rotate_queries_or_keys(t[:, :, :n])
            # Every query has position n, independent of the other queries.
            tail = att.rope.rotate_queries_or_keys(t[:, :, n:].unsqueeze(-2), offset=n)
            return torch.cat([prefix, tail.squeeze(-2)], dim=2)

        q, k = rotate(q), rotate(k)
        a = F.scaled_dot_product_attention(q[:, :, :n], k[:, :, :n], v[:, :, :n], is_causal=True)
        b = F.scaled_dot_product_attention(q[:, :, n:], k, v, attn_mask=mask)
        h = h + att.c_proj(torch.cat([a, b], dim=2).transpose(1, 2).reshape_as(h))
        h = h + block.mlp(block.ln_2(h))
    return model.output_proj(model.transformer_norm(h[:, n:]))[0]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    hp = checkpoint["hyper_parameters"]
    if (hp["task_type"], hp["model_type"], hp["rope"], hp["identity_dim"]) != ("classification", "transformer", True, 0):
        raise ValueError("Expected a logistic RoPE transformer without task IDs")
    model = MultiTaskImplicitInContextLearner(**hp)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()
    data = torch.load(args.data / "test_data.pt", map_location="cpu", weights_only=True)
    refs = torch.load(args.data / "final_results_ctx20.pt", map_location="cpu", weights_only=True)
    if not 0 < args.draws <= len(data["draws"]) == len(refs):
        raise ValueError("Invalid draw count or mismatched data and references")
    query = data["x_query"].to(args.device)
    methods = ["none", "all", "random", "similarity", "median", "hybrid"]
    rows = []
    start = time.perf_counter()
    for i, draw in enumerate(data["draws"][:args.draws]):
        ctx = draw["x_pool"], draw["y_pool"]
        x, clean = map(torch.stack, zip(*draw["prior_tasks_data"]))
        if len(x) != 20 or not 0 < args.k < len(x):
            raise ValueError("Expected 20 prior tasks and 0 < k < 20")
        g = torch.Generator().manual_seed(args.seed + i)
        flips = torch.randperm(len(x), generator=g).argsort()
        permutation = torch.randperm(len(x), generator=g)
        # Held-out outcomes are sampled once, never passed to select() or the model.
        truth = torch.bernoulli((query.cpu() @ draw["w_target"]).sigmoid(), generator=g)
        oracle = refs[i]["mcmc"]["q_final"].double().clamp(1e-10, 1-1e-10)
        for count in range(0, 11, 2):
            bad = flips < count
            y = torch.where(bad[:, None, None], 1 - clean, clean)
            for method in methods:
                if method == "none" and count:
                    rows.append(dict(no_prefix, noise=count / len(x)))
                    continue
                tick = time.perf_counter()
                ids = select(method, x, y, ctx, args.k, permutation)
                inputs = [t.to(args.device) for t in pack(x, y, ctx, ids)]
                if i == count == 0 and method in ("none", "all", "hybrid"):
                    expected = model.predict_independent(*inputs, query[:3])
                    actual = shared_logits(model, *inputs, query)[:3]
                    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
                    print("Verified independent logits", method, (actual-expected).abs().max().item())
                    tick = time.perf_counter()
                    ids = select(method, x, y, ctx, args.k, permutation)
                    inputs = [t.to(args.device) for t in pack(x, y, ctx, ids)]
                logits = shared_logits(model, *inputs, query).cpu().double()
                elapsed = (time.perf_counter() - tick) * 1000
                bce = F.binary_cross_entropy_with_logits
                kl = bce(logits, oracle) - F.binary_cross_entropy(oracle, oracle)
                row = dict(draw=i, noise=count / len(x), method=method, kept=len(ids),
                           bad_kept=int(bad[ids].sum()), accuracy=float(((logits >= 0) == truth).float().mean()),
                           bce=bce(logits, truth.double()).item(), kl=kl.item(),
                           tv=float((logits.sigmoid()-oracle).abs().mean()), ms=elapsed,
                           selected=" ".join(map(str, ids.tolist())))
                if not math.isfinite(row["kl"]):
                    raise ValueError("Invalid predictions")
                if method == "none":
                    no_prefix = row
                rows.append(row)
        if i == 0 or (i+1) % 10 == 0:
            print(f"{i+1}/{args.draws} draws in {time.perf_counter()-start:.1f}s", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "draws.csv", rows)
    summary = []
    for noise in sorted({r["noise"] for r in rows}):
        for method in methods:
            group = [r for r in rows if r["method"] == method and r["noise"] == noise]
            means = {key: statistics.mean(r[key] for r in group)
                     for key in ("kept", "bad_kept", "accuracy", "bce", "kl", "tv", "ms")}
            summary.append(dict(noise=noise, method=method, **means))
    write_csv(args.out / "summary.csv", summary)
    (args.out / "settings.json").write_text(json.dumps(dict(vars(args), torch=torch.__version__,
        queries=len(query), seconds=time.perf_counter()-start), default=str, indent=2))
    # Isolate Matplotlib from the PyTorch OpenMP runtime on Windows.
    subprocess.run([sys.executable, str(Path(__file__).with_name("plot_prior_selection.py")),
                    str(args.out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=Path("results/selection"))
    parser.add_argument("--draws", type=int, default=60)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
