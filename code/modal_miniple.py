"""MiniPLE on Modal: environment checks, Step 1-3 tasks and the Step 5 analyses (launcher v6).

NOT for the final runs: the professor requires the final runs on an RTX 3090
(Vast.ai). Modal has no RTX 3090; we use the A10 (24 GB, Ampere like the 3090).

One-time setup (in a terminal, from this folder):
    python -m modal setup                # opens the browser to log in to Modal
    Then, in https://modal.com/settings/usage, set the Workspace budget (usage limit)
    to $28 and the spend limit to $0: the hard brake below the free $30 of credit.
On macOS/Linux write `python3` instead of `python`, and `VAR=value command` instead of
the PowerShell `$env:VAR = "value"; command` shown below.

Always launch through --task (it checks this month's usage first) and with --detach
(the job keeps running if your terminal or PC disconnects).

STEP 0
    python -m modal run --detach modal_miniple.py --task smoke
        GPU check of the unmodified v1.0.2 code (~5-20 min, well under $1).
    python -m modal run --detach modal_miniple.py --task prepare_validation
        CPU only: rebuilds the frozen validation set and checks its SHA256 (~2 min).

STEP 1 (your own bigram-PLE code)
    $env:MINIPLE_CODE = "C:\\path\\to\\your\\miniple-challenge"
    python -m modal run --detach modal_miniple.py --task gpu_check
        Uploads YOUR local clone (without .git, data, runs, checkpoints), runs its
        tests on the GPU machine, then for ple_bigram_dim = 0, 32, 64 reports the
        parameter count, throughput and peak memory (~5-15 min, about $0.30).

STEP 2 (full training corpus, CPU only, about 6 GB in your Modal volume)
    First, once: create a free Hugging Face account and a READ token, then store it
    in Modal at https://modal.com/secrets -> "Create new secret" -> Hugging Face
    template -> key HF_TOKEN -> name the secret `huggingface`. Never paste the token
    in code, emails, chat or the repo.
    $env:MINIPLE_HF_SECRET = "huggingface"
    python -m modal run modal_miniple.py --task check_hf
        Quick check (~1 min, about $0.01): the token reaches the container, Hugging Face
        accepts it, and both pinned datasets are reachable. Ends with CHECK_HF PASSED.
    python -m modal run --detach modal_miniple.py --task prepare_data
        Rebuilds the 3B-token corpus with the pinned sources, validates it, and prints
        the SHA256 of every file. Expected several hours (not measured yet; the
        validation rebuild ran at about 75k tokens/s, which suggests about 11 h for
        about 3.0B tokens). Expected cost about $3; worst case $6.10 at the 24 h timeout.
        Re-running it later only recomputes the hashes. You can close your PC.
    To see the logs later: python -m modal app logs <app-id>
    To download the hash list: python -m modal volume get miniple-vol /data/ultrafineweb_3b.sha256 .
    $env:MINIPLE_HF_SECRET = "huggingface"
    python -m modal run --detach modal_miniple.py --task prepare_pilot_data
        The small corpus for the Step 3 pilots (about 0.4B tokens, expected about 1.5 h,
        about $0.40, worst case $1.05). It is needed because train.py refuses a schedule whose
        data-mixture boundary differs from the prepared data. Hashes: /data/pilot_400m.sha256

STEP 3 (pilots on the team code; needs pilot_400m in your volume)
    The team code is v1.0.2 + team_code_step1.patch (git apply). The task refuses any other code.
    $env:MINIPLE_CODE = "C:\\path\\to\\your\\patched\\miniple-challenge"
    python -m modal run --detach modal_miniple.py --task pilot --dim 0 --seed 1337
        dim = ple_bigram_dim (0 control, 32 candidate, 64 ablation), seed = training seed.
        Short schedule, 399,769,600 tokens, on an A10. It saves a checkpoint every 250
        updates and RESUMES automatically: if Modal preempts it or anything stops it, run
        the same command again and it continues from the last checkpoint (this is not a new
        attempt). Measured: about 70,000 tokens/s on the A10, peak 19.2 GiB, so about
        2 h and about $2.50; worst case $6.70.
        Results in your volume: /runs/pilot_dim<dim>_seed<seed>/ (metrics.jsonl, train.log)
          python -m modal volume get miniple-vol /runs/pilot_dim0_seed1337/metrics.jsonl .
    python -m modal run modal_miniple.py --task pilot_check --dim 32 --seed 1337
        12-minute dry run of the same command in a scratch folder (startup, compilation,
        memory, first updates), deleted afterwards. About $0.30.

STEP 5 (evaluation-only analyses; needs pilot_400m in your volume, no training)
    Copy step5_tools.py into the root of your patched clone (next to model.py), then:
    $env:MINIPLE_CODE = "C:\\path\\to\\your\\patched\\miniple-challenge"
    Upload your own final checkpoint once (1.4 GB), with the run name as file name:
      python -m modal volume put miniple-vol C:\\path\\to\\final_l3_mix.pt /ckpt/cand_s1338.pt
    GPU tools (A10, a few minutes each, well under $1):
      python -m modal run --detach modal_miniple.py --task step5_gpu --tool pertoken --ckpt control
      python -m modal run --detach modal_miniple.py --task step5_gpu --tool pertoken --ckpt cand_s1338
      python -m modal run --detach modal_miniple.py --task step5_gpu --tool knockout --ckpt cand_s1337
        --ckpt control downloads the supplied v1.1.0 checkpoint into /ckpt/control.pt the
        first time (SHA256 checked); any other name must already be in /ckpt/<name>.pt.
    CPU tools (about 10-20 min for bigrams, seconds for the others, well under $0.50):
      python -m modal run --detach modal_miniple.py --task step5_cpu --tool bigrams
      python -m modal run modal_miniple.py --task step5_cpu --tool bins --ckpt cand_s1338
      python -m modal run modal_miniple.py --task step5_cpu --tool collide --ckpt cand_s1337,cand_s1338,ablation_s1337
        bins/collide read /step5/pertoken_<name>.npy (and pertoken_control.npy, bigrams.npz).
        To add a teammate's file: python -m modal volume put miniple-vol pertoken_cand_s1337.npy /step5/
    Results: python -m modal volume get miniple-vol /step5/ .

Budget brake: a job is refused if this month's usage + its worst-case cost
(timeout x hourly rate) would exceed BUDGET_STOP_USD. Usage data can lag a little,
so the dashboard cap of $28 remains the hard backstop.
"""
import os
import subprocess

import modal

BUDGET_STOP_USD = 27.0
# Worst case = timeout x rate (`python -m modal billing rates`, 2026-11-24):
# A10 $1.10/h; CPU $0.0473/core/h; memory $0.008/GiB/h. Rounded up.
WORST_CASE_USD = {
    "smoke": 1.25,  # 1 h of A10 plus its small default CPU/memory
    "prepare_validation": 0.80,  # 3 h x (4 cores + 8 GiB)
    "gpu_check": 1.00,  # 45 min of A10
    "check_hf": 0.05,  # 10 min x (1 core + 1 GiB)
    "prepare_data": 6.10,  # 24 h x (4 cores + 8 GiB); expected about half of that or less
    "prepare_pilot_data": 1.05,  # 4 h x (4 cores + 8 GiB); expected about 1.5 h
    "pilot": 6.70,  # 6 h of A10 plus its CPU/memory; a resumed run adds its own time
    "pilot_check": 0.40,  # 20 min of A10
    "step5_gpu": 1.25,  # 1 h of A10 plus its small default CPU/memory
    "step5_cpu": 0.40,  # 1 h x (4 cores + 16 GiB)
}

# Team code = v1.0.2 + team_code_step1.patch (Step 1 decision). SHA256 with LF line endings.
TEAM_CODE_SHA256 = {
    "model.py": "16482846c838318be4c94a2dbe02121bc108479d1cd94309ac088e58b7400454",
    "train.py": "3dfe542abc72bdaf25489bc8b41371cb1a9c50ca9df2ddd5a08331de16b7e666",
    "attention_sinks.py": "53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d",
    "muon.py": "1e97ad21b7f2473c1d753e683c027f2f452baf9820fb54d7681c643bf16e57d8",
    "sampled_softmax.py": "9035028cd44ac39a2a94bcbec9f278f4c354b4725d4271033d250c3c086cb11e",
}
# Step 5: the shared analysis script (LF line endings) and the supplied control checkpoint.
STEP5_TOOLS_SHA256 = "23a62f21fbd9a3816168a71282df8316f8494f8ae157dbe28c3bba658886015c"
CONTROL_SHA256 = "c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a"
CONTROL_TAG = "v1.1.0"
# Pilot schedule (Step 3): must match the mix boundary of /vol/data/pilot_400m.
PILOT_SCHEDULE = ["--stage1-tokens", "280000000", "--decay-tokens", "120000000",
                  "--mix-start-tokens", "200000000", "--warmup-tokens", "10000000"]

REPO_URL = "https://github.com/spindro/miniple-challenge.git"
REPO_TAG = "v1.0.2"
REPO_DIR = "/root/miniple"
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)

# Same versions as the project's scripts/install.sh (Python 3.12, PyTorch 2.8.0 + CUDA 12.8,
# Liger 0.8.4, FlashAttention 2.8.3.post1). install.sh itself is not run because it needs a
# GPU at install time, which Modal does not have while building the image.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(f"git clone --depth 1 --branch {REPO_TAG} {REPO_URL} {REPO_DIR}")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        f"pip install -r {REPO_DIR}/requirements.txt packaging ninja psutil einops==0.8.2",
        "pip install --no-deps liger-kernel==0.8.4",
        f"pip install --no-deps '{FLASH_ATTN_WHEEL}'",
    )
)

# Modal re-imports this file inside each container, where the variables set in YOUR shell
# (MINIPLE_CODE, MINIPLE_HF_SECRET) do not exist. A function must be declared identically on
# your PC and in its container, otherwise startup fails with "Function has N dependencies but
# container got M object ids". So each variable is also copied into the environment of the
# image that uses it: the container then reads the same value and rebuilds the same declaration.

# Step 1: your local clone (MINIPLE_CODE) is copied into the container at /root/team.
CODE_DIR = os.environ.get("MINIPLE_CODE", "")
# Forward slashes: Modal rejects Windows backslashes in image environment values
# ("unrecognized escape sequence"), and Windows accepts "C:/..." paths as well.
CODE_DIR = CODE_DIR.replace("\\", "/")
TEAM_DIR = "/root/team"
CODE_IGNORE = [".git", ".venv", "venv", "data", "runs", "**/__pycache__", "**/*.pt"]
if modal.is_local() and CODE_DIR and not os.path.isfile(os.path.join(CODE_DIR, "model.py")):
    raise SystemExit(f"MINIPLE_CODE must point to your clone (the folder with model.py): {CODE_DIR!r}")
team_image = (image.env({"MINIPLE_CODE": CODE_DIR}).add_local_dir(CODE_DIR, TEAM_DIR, ignore=CODE_IGNORE)
              if CODE_DIR else image)

# Step 2: optional Hugging Face token stored as a Modal secret (MINIPLE_HF_SECRET = its name).
HF_SECRET_NAME = os.environ.get("MINIPLE_HF_SECRET", "")
data_image = image.env({"MINIPLE_HF_SECRET": HF_SECRET_NAME}) if HF_SECRET_NAME else image
DATA_SECRETS = ([modal.Secret.from_name(HF_SECRET_NAME, required_keys=["HF_TOKEN"])]
                if HF_SECRET_NAME else [])

app = modal.App("miniple", image=image)
volume = modal.Volume.from_name("miniple-vol", create_if_missing=True)


def sh(cmd: str, cwd: str = REPO_DIR) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def train_steps(model, x, y, steps: int):
    """Eager BF16 forward/backward with AdamW; returns (losses, tokens/s, peak GiB alloc, reserved)."""
    import time

    import torch

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        if step == 2:  # the first steps include CUDA/kernel warm-up
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    tokens = (steps - 2) * x.numel()
    return (losses, tokens / elapsed, torch.cuda.max_memory_allocated() / 2**30,
            torch.cuda.max_memory_reserved() / 2**30)


@app.function(gpu="A10", timeout=60 * 60)
def smoke(micro_batch: int = 4, steps: int = 10):
    import sys

    sh("nvidia-smi")
    sh("python3 scripts/check_starter.py")
    sh("python3 scripts/verify_artifacts.py --checkpoints none")
    sh("python3 -m unittest discover -s tests -v")

    sys.path.insert(0, REPO_DIR)
    import flash_attn
    import torch
    from model import MiniPLE, MiniPLEConfig

    print(f"\nPyTorch {torch.__version__} | FlashAttention {flash_attn.__version__} | "
          f"GPU {torch.cuda.get_device_name(0)} | BF16 {torch.cuda.is_bf16_supported()}")

    torch.manual_seed(1337)
    cfg = MiniPLEConfig(attn_backend="flash", loss_backend="liger")
    model = MiniPLE(cfg).cuda()
    n_params = model.num_parameters()
    print(f"Parameters: {n_params:,} (expected 146,496,016)")
    assert n_params == 146_496_016

    x = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.max_seq_len), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (micro_batch, cfg.max_seq_len), device="cuda")
    losses, tok_s, alloc, reserved = train_steps(model, x, y, steps)
    print(f"Losses: {[round(v, 3) for v in losses]}")
    print(f"Throughput (eager, no torch.compile, AdamW only): {tok_s:,.0f} tokens/s")
    print(f"Peak memory: {alloc:.2f} GiB allocated, {reserved:.2f} GiB reserved")
    assert all(v == v and v < 20 for v in losses), "loss is NaN or exploding"
    print("\nSMOKE TEST PASSED")


@app.function(cpu=4.0, memory=8192, timeout=3 * 60 * 60, volumes={"/vol": volume})
def prepare_validation():
    sh("python3 -u prepare_data.py --out-dir /vol/validation_check --check-validation-only")
    volume.commit()
    print("\nVALIDATION REBUILD PASSED (hash matches the frozen reference)")


@app.function(image=team_image, gpu="A10", timeout=45 * 60)
def gpu_check(micro_batch: int = 4, steps: int = 10):
    import hashlib
    import json
    import sys

    if not os.path.isfile(f"{TEAM_DIR}/model.py"):
        raise SystemExit("Your code was not uploaded: set MINIPLE_CODE to your local clone "
                         "(see the header of modal_miniple.py) and launch again.")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", cwd=TEAM_DIR)
    for name in ("model.py", "train.py", "scripts/train.sh"):
        with open(f"{TEAM_DIR}/{name}", "rb") as f:
            print(f"sha256 {name}: {hashlib.sha256(f.read()).hexdigest()}")
    sh("python3 -m unittest discover -s tests -v", cwd=TEAM_DIR)

    sys.path.insert(0, TEAM_DIR)
    import torch
    from model import MiniPLE, MiniPLEConfig

    vocab, seq = MiniPLEConfig().vocab_size, MiniPLEConfig().max_seq_len
    gen = torch.Generator().manual_seed(1337)  # the same batch for every configuration
    x = torch.randint(0, vocab, (micro_batch, seq), generator=gen).cuda()
    y = torch.randint(0, vocab, (micro_batch, seq), generator=gen).cuda()

    results = []
    for dim in (0, 32, 64):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(attn_backend="flash", loss_backend="liger", ple_bigram_dim=dim)
        model = MiniPLE(cfg).cuda()
        n_params = model.num_parameters()
        losses, tok_s, alloc, reserved = train_steps(model, x, y, steps)
        results.append({
            "ple_bigram_dim": dim, "parameters": n_params,
            "tokens_per_s": round(tok_s), "peak_alloc_gib": round(alloc, 2),
            "peak_reserved_gib": round(reserved, 2),
            "first_loss": round(losses[0], 4), "last_loss": round(losses[-1], 4),
            "finite": all(v == v and v < 20 for v in losses),
        })
        del model
        torch.cuda.empty_cache()

    base = results[0]["tokens_per_s"]
    print("\n dim | parameters  | tokens/s | vs dim 0 | peak alloc GiB | loss first -> last")
    for r in results:
        r["throughput_vs_dim0"] = round(r["tokens_per_s"] / base, 3)
        print(f" {r['ple_bigram_dim']:>3} | {r['parameters']:,} | {r['tokens_per_s']:>8,} | "
              f"{r['throughput_vs_dim0']:>8} | {r['peak_alloc_gib']:>14} | "
              f"{r['first_loss']} -> {r['last_loss']}")
    print("GPU_CHECK_JSON " + json.dumps(results))
    ok = all(r["parameters"] == 146_496_016 and r["finite"] for r in results)
    print("\nGPU CHECK PASSED" if ok else "\nGPU CHECK FAILED (see parameters/finite above)")
    if not ok:
        raise SystemExit(1)


@app.function(image=data_image, cpu=1.0, memory=1024, timeout=10 * 60, secrets=DATA_SECRETS)
def check_hf():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    print("Hugging Face token:", "yes" if token else "NO", flush=True)
    if not token:
        raise SystemExit("CHECK_HF FAILED: no token. Create the Modal secret `huggingface` "
                         "(key HF_TOKEN) and launch with MINIPLE_HF_SECRET=huggingface.")
    api = HfApi(token=token)
    print("Token accepted for Hugging Face user:", api.whoami().get("name"))
    for repo, revision in (("openbmb/Ultra-FineWeb", "02c85641e3d19a854be2e09139c25adaa9518063"),
                           ("openbmb/Ultra-FineWeb-L3", "bc3b1ba986fcaef6871b9790a413b16267c2de0f")):
        info = api.dataset_info(repo, revision=revision)
        print(f"Dataset reachable: {repo} @ {info.sha}")
    print("\nCHECK_HF PASSED: you can launch prepare_data")


# (stage1, decay, mix_start) tokens. train.py refuses a schedule whose mix boundary differs
# from the prepared metadata, so the Step 3 pilots need their own, smaller corpus.
CORPORA = {
    "ultrafineweb_3b": (2_100_000_000, 900_000_000, 1_500_000_000),  # Step 2: scripts/train.sh recipe
    "pilot_400m": (280_000_000, 120_000_000, 200_000_000),  # Step 3 pilot schedule
}


def prepare_corpus(name: str) -> None:
    import hashlib
    import pathlib

    stage1, decay, mix = CORPORA[name]
    out = pathlib.Path(f"/vol/data/{name}")
    print("Hugging Face token:", "yes" if os.environ.get("HF_TOKEN")
          else "NO (anonymous downloads, lower rate limits)", flush=True)
    if (out / "metadata.json").exists():
        print("Data already prepared in this volume: only re-validating and re-hashing.")
    else:
        sh(f"python3 -u prepare_data.py --out-dir {out} --stage1-tokens {stage1} "
           f"--decay-tokens {decay} --mix-start-tokens {mix} --val-tokens 5000000")
        volume.commit()
    sh(f"CUDA_VISIBLE_DEVICES='' python3 -u train.py --data-dir {out} --validate-data-only")

    lines = []
    for path in sorted(out.iterdir()):
        if path.is_file() and (path.suffix == ".bin" or path.name == "metadata.json"):
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    digest.update(chunk)
            lines.append(f"{digest.hexdigest()}  {path.name}  {path.stat().st_size} bytes")
    text = "\n".join(lines) + "\n"
    (out.parent / f"{name}.sha256").write_text(text)
    volume.commit()
    print(f"\nSHA256 of {name} (the .bin files must match the other members):\n" + text)
    print("DATA PREPARATION PASSED")


@app.function(image=data_image, cpu=4.0, memory=8192, timeout=24 * 60 * 60,
              volumes={"/vol": volume}, secrets=DATA_SECRETS)
def prepare_data():
    prepare_corpus("ultrafineweb_3b")


@app.function(image=data_image, cpu=4.0, memory=8192, timeout=4 * 60 * 60,
              volumes={"/vol": volume}, secrets=DATA_SECRETS)
def prepare_pilot_data():
    prepare_corpus("pilot_400m")


def check_team_code() -> None:
    import hashlib

    bad = []
    for name, expected in TEAM_CODE_SHA256.items():
        with open(f"{TEAM_DIR}/{name}", "rb") as f:
            got = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
        print(f"sha256 {name}: {got} {'OK' if got == expected else 'MISMATCH'}", flush=True)
        if got != expected:
            bad.append(name)
    if bad:
        raise SystemExit(f"Not the team code (v1.0.2 + team_code_step1.patch): {bad}")


def summarize_run(out) -> list:
    import json
    import statistics

    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    vals = [r for r in rows if r.get("event") == "validation"]
    speeds = [r["tokens_per_second"] for r in rows
              if r.get("event") == "train" and r.get("tokens_per_second")]
    print("\nscheduled validations (tokens -> full-vocabulary CE):")
    for v in vals:
        print(f"  {v['tokens']:>13,}  {v['loss']:.6f}")
    if speeds:
        print(f"median training throughput: {statistics.median(speeds):,.0f} tokens/s")
    peaks = [line for line in (out / "train.log").read_text().splitlines() if "peak" in line]
    if peaks:
        print("last memory line:", peaks[-1].strip())
    return rows


def run_pilot(dim: int, seed: int, out_dir: str, max_seconds: float = 0.0) -> list:
    import pathlib
    import threading
    import time

    check_team_code()
    data = "/vol/data/pilot_400m"
    if not os.path.isfile(f"{data}/metadata.json"):
        raise SystemExit("pilot_400m is not in your volume: run --task prepare_pilot_data first.")
    out = pathlib.Path(out_dir)
    if (out / "final_l3_mix.pt").exists():
        print("This pilot is already complete; showing its results.")
        return summarize_run(out)
    resume = out / "latest.pt"
    if out.exists() and not resume.exists():
        # Stopped before its first checkpoint: keep the old logs, start again cleanly.
        out.rename(out.with_name(f"{out.name}_aborted_{int(time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    # Same trainer arguments as scripts/train.sh, except the pilot schedule and a
    # checkpoint every 250 updates (instead of 1000) so a preempted pilot loses little.
    cmd = ["python3", "-u", "train.py", "--data-dir", data, "--out-dir", str(out), *PILOT_SCHEDULE,
           "--micro-batch", "20", "--grad-accum", "4", "--seq-len", "2048",
           "--lr", "6e-4", "--muon-lr", "8e-4",
           "--attn", "flash", "--loss-backend", "liger", "--dtype", "bf16",
           "--sampled-softmax", "pr360", "--full-softmax-at-decay",
           "--compile", "--compile-mode", "max-autotune-no-cudagraphs",
           "--log-interval", "10", "--eval-interval", "250", "--eval-sequences", "128",
           "--save-interval", "250", "--seed", str(seed), "--ple-bigram-dim", str(dim)]
    if resume.exists():
        cmd += ["--resume", str(resume)]
        print(f"RESUMING from {resume}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", TORCHINDUCTOR_COMPILE_THREADS="4",
               PYTHONUNBUFFERED="1")
    stop = threading.Event()

    def commit_regularly():  # keep the volume copy of checkpoints and logs current
        while not stop.wait(120):
            try:
                volume.commit()
            except Exception as exc:
                print("volume commit failed:", exc, flush=True)

    threading.Thread(target=commit_regularly, daemon=True).start()
    start = time.time()
    with (out / "train.log").open("a") as log:
        proc = subprocess.Popen(cmd, cwd=TEAM_DIR, env=env, text=True, bufsize=1,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            if max_seconds and time.time() - start > max_seconds:
                proc.terminate()
                break
        code = proc.wait()
    stop.set()
    volume.commit()
    if max_seconds:
        return summarize_run(out) if (out / "metrics.jsonl").exists() else []
    if code != 0:
        raise SystemExit(f"PILOT FAILED (exit code {code}). Run the same command again: it "
                         "resumes from the last checkpoint.")
    rows = summarize_run(out)
    print("\nPILOT COMPLETE")
    return rows


@app.function(image=team_image, gpu="A10", timeout=6 * 60 * 60, volumes={"/vol": volume})
def pilot(dim: int, seed: int):
    run_pilot(dim, seed, f"/vol/runs/pilot_dim{dim}_seed{seed}")


@app.function(image=team_image, gpu="A10", timeout=20 * 60, volumes={"/vol": volume})
def pilot_check(dim: int, seed: int):
    import shutil
    import time

    out = f"/vol/runs/_pilot_check_{int(time.time())}"
    rows = run_pilot(dim, seed, out, max_seconds=12 * 60)
    shutil.rmtree(out, ignore_errors=True)
    volume.commit()
    trained = [r for r in rows if r.get("event") == "train"]
    if not trained:
        raise SystemExit("PILOT CHECK FAILED: no training step was logged in 12 minutes.")
    print(f"\nPILOT CHECK PASSED: reached update {trained[-1]['step']} in 12 minutes "
          "(scratch folder deleted)")


STEP5_DIR = "/vol/step5"
CKPT_DIR = "/vol/ckpt"
STEP5_TOOLS = {"step5_gpu": ("pertoken", "knockout"), "step5_cpu": ("bigrams", "bins", "collide")}


def file_sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def step5_setup() -> str:
    """Team code and analysis script checks; returns the validation data folder."""
    check_team_code()
    path = f"{TEAM_DIR}/step5_tools.py"
    if not os.path.isfile(path):
        raise SystemExit("step5_tools.py is missing: copy it into the root of your clone (next to model.py).")
    with open(path, "rb") as f:
        got = __import__("hashlib").sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    print(f"sha256 step5_tools.py: {got} {'OK' if got == STEP5_TOOLS_SHA256 else 'MISMATCH'}", flush=True)
    if got != STEP5_TOOLS_SHA256:
        raise SystemExit("Not the team's step5_tools.py: use the file from the Step 5 email.")
    os.makedirs(STEP5_DIR, exist_ok=True)
    data = "/vol/data/pilot_400m"
    if not os.path.isfile(f"{data}/val_l2.bin"):
        raise SystemExit("pilot_400m is not in your volume (it holds the validation file and the "
                         "training sample): tell the coordinator.")
    return data


def checkpoint_path(name: str) -> str:
    import re
    import shutil

    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise SystemExit(f"bad checkpoint name {name!r}: use letters, digits and _ only")
    path = f"{CKPT_DIR}/{name}.pt"
    if name == "control" and not os.path.isfile(path):
        ref = "/tmp/ref110"
        sh(f"git clone --depth 1 --branch {CONTROL_TAG} {REPO_URL} {ref}")
        sh("python3 scripts/download_checkpoints.py --checkpoint 3b", cwd=ref)
        got = file_sha256(f"{ref}/baselines/3b/final_l3_mix.pt")
        if got != CONTROL_SHA256:
            raise SystemExit(f"control checkpoint SHA256 mismatch: {got}")
        os.makedirs(CKPT_DIR, exist_ok=True)
        shutil.copy(f"{ref}/baselines/3b/final_l3_mix.pt", path)
        volume.commit()
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is not in your volume. Upload it first: python -m modal volume put "
                         f"miniple-vol <your final_l3_mix.pt> /ckpt/{name}.pt")
    if name == "control" and file_sha256(path) != CONTROL_SHA256:
        raise SystemExit("/ckpt/control.pt is not the supplied control checkpoint")
    return path


@app.function(image=team_image, gpu="A10", timeout=60 * 60, volumes={"/vol": volume})
def step5_gpu(tool: str, ckpt: str):
    data = step5_setup()
    sh("nvidia-smi --query-gpu=name,driver_version --format=csv", cwd=TEAM_DIR)
    path = checkpoint_path(ckpt)
    out = f"{STEP5_DIR}/{tool}_{ckpt}" + (".json" if tool == "knockout" else "")
    sh(f"python3 -u step5_tools.py {tool} --checkpoint {path} --data-dir {data} --out {out}", cwd=TEAM_DIR)
    volume.commit()
    print(f"\nSTEP5 {tool.upper()} DONE: {out}*  (download: python -m modal volume get miniple-vol "
          f"/step5/ .)")


@app.function(image=team_image, cpu=4.0, memory=16384, timeout=60 * 60, volumes={"/vol": volume})
def step5_cpu(tool: str, ckpt: str):
    data = step5_setup()
    d = STEP5_DIR
    if tool == "bigrams":
        cmd = (f"python3 -u step5_tools.py bigrams --data-dir {data} "
               f"--train-file {data}/stage1_l2.bin --train-tokens 100000000 --out {d}/bigrams")
    elif tool == "bins":
        cmd = (f"python3 -u step5_tools.py bins --control {d}/pertoken_control.npy "
               f"--run {d}/pertoken_{ckpt}.npy --bigrams {d}/bigrams.npz --out {d}/bins_{ckpt}.json")
    else:
        runs = " ".join(f"{d}/pertoken_{name}.npy" for name in ckpt.split(","))
        cmd = (f"python3 -u step5_tools.py collide --control {d}/pertoken_control.npy "
               f"--run {runs} --bigrams {d}/bigrams.npz --out {d}/collide.json")
    sh(cmd, cwd=TEAM_DIR)
    volume.commit()
    print(f"\nSTEP5 {tool.upper()} DONE (download: python -m modal volume get miniple-vol /step5/ .)")


TASKS = {"smoke": smoke, "prepare_validation": prepare_validation,
         "gpu_check": gpu_check, "check_hf": check_hf, "prepare_data": prepare_data,
         "prepare_pilot_data": prepare_pilot_data, "pilot": pilot, "pilot_check": pilot_check,
         "step5_gpu": step5_gpu, "step5_cpu": step5_cpu}
PILOT_TASKS = ("pilot", "pilot_check")


@app.local_entrypoint()
def main(task: str = "", dim: int = -1, seed: int = 1337, tool: str = "", ckpt: str = ""):
    if task not in TASKS:
        raise SystemExit(f"Choose a task with --task: {', '.join(TASKS)}")
    if task in STEP5_TOOLS:
        if tool not in STEP5_TOOLS[task]:
            raise SystemExit(f"{task} needs --tool {' or '.join(STEP5_TOOLS[task])}")
        if tool != "bigrams" and not ckpt:
            raise SystemExit(f"--tool {tool} needs --ckpt (a run name, e.g. control or cand_s1338)")
    if (task == "gpu_check" or task in PILOT_TASKS or task in STEP5_TOOLS) and not CODE_DIR:
        raise SystemExit(f"{task} needs MINIPLE_CODE set to your local clone (see the header).")
    if task in PILOT_TASKS and dim not in (0, 32, 64):
        raise SystemExit(f"{task} needs --dim 0, 32 or 64 (and --seed).")
    try:
        summary = modal.Workspace.from_context().billing.summary(cycle="this month")
        usage = float(summary.metered_cost)
    except Exception as exc:  # never launch blind
        raise SystemExit(f"BUDGET CHECK FAILED ({exc}). Nothing was launched. "
                         "Check https://modal.com/settings/usage and retry.")
    worst = WORST_CASE_USD[task]
    print(f"Modal usage this month: ${usage:.2f} | worst case for '{task}': ${worst:.2f} | "
          f"brake at ${BUDGET_STOP_USD:.2f}")
    if usage + worst > BUDGET_STOP_USD:
        raise SystemExit("BUDGET BRAKE: job NOT launched. Report this to the coordinator.")
    if task in PILOT_TASKS:
        TASKS[task].remote(dim, seed)
    elif task in STEP5_TOOLS:
        TASKS[task].remote(tool, ckpt)
    else:
        TASKS[task].remote()
