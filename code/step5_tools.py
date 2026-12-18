"""MiniPLE Step 5 analysis tools (team code v1.0.2 + team_code_step1.patch).

Put this file in the root of the team repository (next to model.py and train.py).
Every subcommand is evaluation-only: no training, no change to any checkpoint file.

  pertoken  per-token CE of one checkpoint on the frozen validation set (128 x 2048)
            -> <out>.npy (float32, 262,144 values) + <out>.json
  knockout  validation CE of a bigram checkpoint with its bigram PLE channels zeroed:
            none, all layers, then each layer alone -> <out>.json
  bigrams   bigram statistics: training-sample counts and hash-row collisions for
            every validation position -> <out>.npz + <out>.json
  bins      mean CE difference (run - control) per training-frequency bin -> <out>.json
  collide   mean CE difference for colliding vs non-colliding positions -> <out>.json

Conventions (fixed for the whole team):
- Validation: the first 128 x 2048 + 1 tokens of val_l2.bin, exactly as
  scripts/evaluate_loss.py reads them. Position i (0..262,143) predicts token i + 1
  from the input tokens 0..i of its 2048-token row.
- The bigram of position i is the INPUT pair (x[i-1], x[i]) that the bigram PLE looks
  up for that position. At the first position of each row x[i-1] is the reserved id
  32768 ("no previous token"), as in model.ple_bigram_rows; these 128 positions get
  train_count = -1 and are left out of the frequency bins.
- Training sample for counts: the first --train-tokens tokens (default 100,000,000)
  of the given training file. Never the validation file.
- Uncertainty: 95% bootstrap interval over the 128 validation sequences
  (2,000 resamples, seed 1234).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SEQUENCES = 128
SEQ_LEN = 2048
N_POS = SEQUENCES * SEQ_LEN
BOOT = 2000
BOOT_SEED = 1234
FREQ_EDGES = [0, 1, 10, 100, 1_000, 10_000, 100_000]  # bins: [0,1), [1,10), ..., [100k, inf)
TOP_N = (1_000, 10_000, 32_768)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))


def validation_tokens(data_dir: Path, check: bool = True) -> tuple[np.ndarray, str]:
    """The 128 x 2048 + 1 validation tokens, checked like scripts/evaluate_loss.py."""
    if check:
        from evaluate_loss import validation_files
        path, val_sha = validation_files(data_dir)
    else:  # only for the self-test on synthetic data
        path, val_sha = data_dir / "val_l2.bin", "unchecked"
    tok = np.fromfile(path, dtype=np.uint16, count=N_POS + 1).astype(np.int64)
    if tok.size != N_POS + 1:
        raise ValueError("validation file too short")
    return tok, val_sha


def load_model(checkpoint: Path, device: torch.device):
    from model import MiniPLE, MiniPLEConfig
    # Only load instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    step = int(state["step"]) + 1
    del state
    return model.to(device).eval(), cfg, step


def pick_device(name: str) -> tuple[torch.device, torch.dtype]:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    return device, dtype


def autocast(device, dtype):
    import contextlib
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def official_mean_ce(model, tok: np.ndarray, device, dtype, batch: int = 20) -> float:
    """Same computation as train.evaluate (model(x, y) loss, weighted by sequences)."""
    total, seen = 0.0, 0
    for start in range(0, SEQUENCES, batch):
        take = min(batch, SEQUENCES - start)
        chunk = torch.from_numpy(tok[start * SEQ_LEN: (start + take) * SEQ_LEN + 1]).to(device)
        x = chunk[:-1].view(take, SEQ_LEN)
        y = chunk[1:].view(take, SEQ_LEN)
        with autocast(device, dtype):
            loss = model(x, y)
        total += float(loss) * take
        seen += take
    return total / seen


@torch.no_grad()
def per_token_ce(model, tok: np.ndarray, device, dtype, batch: int = 4) -> np.ndarray:
    """CE of every validation position, logits in FP32 from the BF16 hidden states."""
    out = np.empty(N_POS, dtype=np.float32)
    weight = model.token_embedding.weight.float()
    for start in range(0, SEQUENCES, batch):
        take = min(batch, SEQUENCES - start)
        chunk = torch.from_numpy(tok[start * SEQ_LEN: (start + take) * SEQ_LEN + 1]).to(device)
        x = chunk[:-1].view(take, SEQ_LEN)
        y = chunk[1:].reshape(-1)
        with autocast(device, dtype):
            hidden = model._decoder(x)
        hidden = hidden.reshape(-1, hidden.size(-1))
        ce = torch.empty(hidden.size(0), device=device)
        for a in range(0, hidden.size(0), 2048):
            logits = F.linear(hidden[a:a + 2048].float(), weight)
            ce[a:a + 2048] = F.cross_entropy(logits, y[a:a + 2048], reduction="none")
        out[start * SEQ_LEN: (start + take) * SEQ_LEN] = ce.cpu().numpy()
    return out


def cmd_pertoken(a):
    device, dtype = pick_device(a.device)
    tok, val_sha = validation_tokens(a.data_dir, not a.unchecked)
    model, cfg, step = load_model(a.checkpoint, device)
    ce = per_token_ce(model, tok, device, dtype)
    official = official_mean_ce(model, tok, device, dtype)
    if not np.isfinite(ce).all():
        raise SystemExit("non-finite per-token CE")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), ce)
    diff = float(ce.mean()) - official
    write_json(out.with_suffix(".json"), {
        "checkpoint": str(a.checkpoint), "checkpoint_sha256": sha256_file(a.checkpoint),
        "step": step, "ple_bigram_dim": cfg.ple_bigram_dim,
        "validation_sha256": val_sha, "positions": N_POS,
        "mean_per_token_ce": float(ce.mean()), "official_ce_same_run": official,
        "difference": diff, "consistent": abs(diff) < 2e-3,
        "npy": str(out.with_suffix(".npy").name),
        "npy_sha256": sha256_file(out.with_suffix(".npy")),
        "device": str(device), "dtype": str(dtype), "torch_version": torch.__version__,
    })
    if abs(diff) >= 2e-3:
        raise SystemExit("STOP: per-token mean differs from the official CE by >= 0.002")


@torch.no_grad()
def cmd_knockout(a):
    device, dtype = pick_device(a.device)
    tok, val_sha = validation_tokens(a.data_dir, not a.unchecked)
    model, cfg, step = load_model(a.checkpoint, device)
    emb = model.ple_bigram_embedding
    if emb is None:
        raise SystemExit("this checkpoint has no bigram PLE channels (ple_bigram_dim = 0)")
    bd, n_layers = cfg.ple_bigram_dim, cfg.n_layers
    original = emb.weight.detach().clone()

    def score(layers):
        emb.weight.copy_(original)
        for l in layers:
            emb.weight[:, l * bd:(l + 1) * bd] = 0
        value = official_mean_ce(model, tok, device, dtype)
        emb.weight.copy_(original)
        return value

    base = score([])
    rows = {"none": base, "all": score(range(n_layers))}
    for l in range(n_layers):
        rows[f"layer_{l:02d}"] = score([l])
    write_json(Path(a.out), {
        "checkpoint": str(a.checkpoint), "checkpoint_sha256": sha256_file(a.checkpoint),
        "step": step, "ple_bigram_dim": bd, "n_layers": n_layers,
        "attention_pattern": cfg.attention_pattern, "validation_sha256": val_sha,
        "what_is_zeroed": "the static bigram PLE lookup (ple_bigram_embedding columns of "
                          "the layer); the contextual PLE projection is unchanged",
        "ce": rows, "ce_increase": {k: v - base for k, v in rows.items()},
        "device": str(device), "dtype": str(dtype), "torch_version": torch.__version__,
    })


def bigram_ids(prev: np.ndarray, cur: np.ndarray, vocab: int = 32768) -> np.ndarray:
    return prev.astype(np.int64) * (vocab + 1) + cur.astype(np.int64)


def hash_rows(pair: np.ndarray) -> np.ndarray:
    """Same Knuth hash as model.ple_bigram_rows (exact in int64 for this vocabulary)."""
    return ((pair * 2654435761) & 0xFFFFFFFF) >> 17


def cmd_bigrams(a):
    from model import ple_bigram_rows, PLE_BIGRAM_ROWS
    vocab = 32768
    tok, val_sha = validation_tokens(a.data_dir, not a.unchecked)
    # validation input bigram of every position (first position of a row: reserved prev)
    x = tok[:-1].reshape(SEQUENCES, SEQ_LEN)
    prev = np.concatenate([np.full((SEQUENCES, 1), vocab), x[:, :-1]], axis=1)
    v_pair = bigram_ids(prev, x).reshape(-1)
    v_row = hash_rows(v_pair)
    # cross-check with the model's own hash function
    ref = ple_bigram_rows(torch.from_numpy(x[:4]), vocab).numpy().reshape(-1)
    assert np.array_equal(ref, v_row[:4 * SEQ_LEN]), "hash mismatch with model.ple_bigram_rows"

    train = np.fromfile(a.train_file, dtype=np.uint16, count=a.train_tokens).astype(np.int64)
    if train.size != a.train_tokens:
        raise SystemExit(f"training file has only {train.size} tokens")
    # training pairs in the contiguous stream (no row boundaries: rows are not fixed in training)
    t_pair = bigram_ids(train[:-1], train[1:])
    del train
    uniq, counts = np.unique(t_pair, return_counts=True)
    del t_pair
    idx = np.searchsorted(uniq, v_pair)
    idx_c = np.minimum(idx, uniq.size - 1)
    v_count = np.where(uniq[idx_c] == v_pair, counts[idx_c], 0).astype(np.int64)
    # first position of each row: no previous token, so no bigram (excluded from the bins)
    v_count.reshape(SEQUENCES, SEQ_LEN)[:, 0] = -1

    order = np.argsort(-counts, kind="stable")
    stats, v_collide = {}, {}
    u_rows = hash_rows(uniq)
    for n in TOP_N:
        top = order[:n]
        top_rows = u_rows[top]
        row_n = np.bincount(top_rows, minlength=PLE_BIGRAM_ROWS)
        shared = row_n[top_rows] > 1
        expected = 1 - (1 - 1 / PLE_BIGRAM_ROWS) ** (n - 1)
        stats[f"top_{n}"] = {
            "bigrams": int(n), "share_in_a_shared_row": float(shared.mean()),
            "share_expected_uniform_hash": float(expected),
            "rows_used": int((row_n > 0).sum()),
            "train_token_coverage": float(counts[top].sum() / counts.sum()),
        }
        # a validation position "collides" if its bigram is in the top-n and its row
        # holds another top-n bigram
        in_top = np.zeros(uniq.size, dtype=bool)
        in_top[top] = True
        found = uniq[idx_c] == v_pair
        v_in_top = found & in_top[idx_c]
        v_collide[n] = (v_in_top & (row_n[v_row] > 1)).astype(np.int8)
        v_collide[f"in_top_{n}"] = v_in_top.astype(np.int8)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), pair=v_pair, row=v_row, train_count=v_count,
                        **{f"collide_top_{n}": v_collide[n] for n in TOP_N},
                        **{f"in_top_{n}": v_collide[f"in_top_{n}"] for n in TOP_N})
    hist = np.histogram(v_count, bins=FREQ_EDGES + [np.iinfo(np.int64).max])[0]
    write_json(out.with_suffix(".json"), {
        "train_file": str(a.train_file), "train_file_sha256": sha256_file(Path(a.train_file)),
        "train_tokens_used": int(a.train_tokens), "distinct_train_bigrams": int(uniq.size),
        "hash_rows": PLE_BIGRAM_ROWS, "validation_sha256": val_sha,
        "validation_positions_per_freq_bin": {bin_name(i): int(h) for i, h in enumerate(hist)},
        "validation_row_start_positions_excluded": SEQUENCES,
        "validation_unseen_bigram_share": float((v_count == 0).sum() / (v_count >= 0).sum()),
        "collisions": stats,
        "npz": out.with_suffix(".npz").name,
        "content_sha256": content_hash(v_pair, v_row, v_count, v_collide),
    })


def content_hash(*arrays) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        if isinstance(arr, dict):
            for k in sorted(arr, key=str):
                h.update(np.ascontiguousarray(arr[k]).tobytes())
        else:
            h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def bin_name(i: int) -> str:
    lo = FREQ_EDGES[i]
    hi = FREQ_EDGES[i + 1] if i + 1 < len(FREQ_EDGES) else None
    return f"[{lo},{hi})" if hi is not None else f"[{lo},inf)"


def boot_mean(delta: np.ndarray, mask: np.ndarray, rng) -> tuple[float, float, float]:
    """Mean of delta over mask, with a 95% bootstrap interval over the 128 sequences."""
    d = delta.reshape(SEQUENCES, SEQ_LEN)
    m = mask.reshape(SEQUENCES, SEQ_LEN).astype(np.float64)
    s = (d * m).sum(1)
    n = m.sum(1)
    if n.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    est = s.sum() / n.sum()
    picks = rng.integers(0, SEQUENCES, size=(BOOT, SEQUENCES))
    bs = s[picks].sum(1) / np.maximum(n[picks].sum(1), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def load_ce(path: str) -> np.ndarray:
    ce = np.load(path)
    if ce.shape != (N_POS,):
        raise SystemExit(f"{path}: expected {N_POS} values")
    return ce.astype(np.float64)


def cmd_bins(a):
    ctrl, run = load_ce(a.control), load_ce(a.run)
    bg = np.load(a.bigrams)
    count = bg["train_count"]
    delta = run - ctrl
    rng = np.random.default_rng(BOOT_SEED)
    edges = FREQ_EDGES + [np.iinfo(np.int64).max]
    rows = {}
    for i in range(len(FREQ_EDGES)):
        mask = (count >= edges[i]) & (count < edges[i + 1])
        est, lo, hi = boot_mean(delta, mask, rng)
        rows[bin_name(i)] = {"positions": int(mask.sum()), "mean_delta": est,
                             "ci95": [lo, hi], "mean_ce_control": float(ctrl[mask].mean()) if mask.any() else None}
    est, lo, hi = boot_mean(delta, np.ones(N_POS, bool), rng)
    write_json(Path(a.out), {
        "control_npy": a.control, "control_npy_sha256": sha256_file(Path(a.control)),
        "run_npy": a.run, "run_npy_sha256": sha256_file(Path(a.run)),
        "bigrams_npz_sha256": sha256_file(Path(a.bigrams)),
        "delta": "run minus control, nats per token (negative = run better)",
        "bin_by": "training-sample count of the input bigram (x[i-1], x[i])",
        "overall": {"mean_delta": est, "ci95": [lo, hi]}, "bins": rows,
        "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED, "unit": "validation sequence"},
    })


def cmd_collide(a):
    ctrl = load_ce(a.control)
    bg = np.load(a.bigrams)
    rng = np.random.default_rng(BOOT_SEED)
    out = {"control_npy_sha256": sha256_file(Path(a.control)),
           "bigrams_npz_sha256": sha256_file(Path(a.bigrams)),
           "delta": "run minus control, nats per token (negative = run better)", "runs": {}}
    for run_path in a.run:
        delta = load_ce(run_path) - ctrl
        res = {"npy_sha256": sha256_file(Path(run_path))}
        for n in TOP_N:
            in_top = bg[f"in_top_{n}"].astype(bool)
            col = bg[f"collide_top_{n}"].astype(bool)
            r = {}
            for name, mask in (("colliding", in_top & col), ("not_colliding", in_top & ~col)):
                est, lo, hi = boot_mean(delta, mask, rng)
                r[name] = {"positions": int(mask.sum()), "mean_delta": est, "ci95": [lo, hi]}
            res[f"top_{n}"] = r
        out["runs"][run_path] = res
    write_json(Path(a.out), out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pertoken", "knockout"):
        s = sub.add_parser(name)
        s.add_argument("--checkpoint", type=Path, required=True)
        s.add_argument("--data-dir", type=Path, required=True, help="folder with val_l2.bin, metadata.json, tokenizer.json")
        s.add_argument("--out", required=True)
        s.add_argument("--device", default="auto")
        s.add_argument("--unchecked", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("bigrams")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--train-file", type=Path, required=True)
    s.add_argument("--train-tokens", type=int, default=100_000_000)
    s.add_argument("--out", required=True)
    s.add_argument("--unchecked", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("bins")
    s.add_argument("--control", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--bigrams", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("collide")
    s.add_argument("--control", required=True)
    s.add_argument("--run", required=True, nargs="+")
    s.add_argument("--bigrams", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"pertoken": cmd_pertoken, "knockout": cmd_knockout, "bigrams": cmd_bigrams,
     "bins": cmd_bins, "collide": cmd_collide}[a.cmd](a)


if __name__ == "__main__":
    main()
