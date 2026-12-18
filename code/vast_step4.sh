#!/usr/bin/env bash
# MiniPLE Step 4 helper for ONE rented Vast.ai RTX 3090 (Linux x86_64, Ubuntu 24.04 image).
# It only wraps the official repository commands and adds checks; it does not change any training setting.
#
# Layout expected in the home directory of the instance:
#   ~/vast_step4.sh             this file
#   ~/team_code_step1.patch     SHA256 abf6a593475bfdfc9ed384f23b14b84066f9dba83eb087f670d37d689b34da5f
#
# Usage:  RUN=<run> bash ~/vast_step4.sh <command>
#   RUN = cand_s1337     candidate,  ple_bigram_dim 32, seed 1337   (primary run)
#         cand_s1338     candidate,  ple_bigram_dim 32, seed 1338   (seed check)
#         ablation_s1337 ablation,   ple_bigram_dim 64, seed 1337
#         control        no training: control re-score + control benchmarks only
#
# Commands, in order:
#   setup    apt packages, both clones, team patch, hash checks, GPU check, install.sh, unit tests
#   data     prepare the full 3B corpus (CPU, about 2-3 h) and check it against baselines/3b/data.sha256
#   rescore  download the supplied v1.1.0 control checkpoint and re-score it with our evaluator (about 2 min)
#   train    start the full run inside tmux session "train" (about 11 h); safe to close SSH afterwards
#   resume   continue an interrupted run from latest.pt, inside tmux
#   status   show the last log lines
#   eval     frozen-validation CE of the final checkpoint (BF16, batch 20)
#   bench    full zero-shot benchmark suite (no --limit) on the final checkpoint (or the control)
#   collect  pack the logs and results into ~/step4_<RUN>.tar.gz and print SHA256s
set -euo pipefail

HOME_DIR="$HOME"
TEAM="$HOME_DIR/miniple-team"
REF="$HOME_DIR/ref110"
OUT="$HOME_DIR/step4_out"
DATA="data/ultrafineweb_3b"
PATCH="$HOME_DIR/team_code_step1.patch"
PATCH_SHA="abf6a593475bfdfc9ed384f23b14b84066f9dba83eb087f670d37d689b34da5f"
CONTROL_SHA="c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a"
CONTROL_CE="3.0082439556717873"
REPO="https://github.com/spindro/miniple-challenge.git"

RUN="${RUN:-}"
case "$RUN" in
  cand_s1337)     DIM=32; SEED=1337 ;;
  cand_s1338)     DIM=32; SEED=1338 ;;
  ablation_s1337) DIM=64; SEED=1337 ;;
  control)        DIM=0;  SEED=1337 ;;
  *) echo "Set RUN to cand_s1337, cand_s1338, ablation_s1337 or control (example: RUN=cand_s1337 bash ~/vast_step4.sh setup)" >&2; exit 2 ;;
esac
RUN_DIR="runs/$RUN"
PY="$TEAM/.venv/bin/python"
mkdir -p "$OUT/env"

say() { printf '\n=== %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

check_team_code() {
  say "team-code SHA256 check"
  local bad=0 name want got
  while read -r name want; do
    got="$(tr -d '\r' < "$TEAM/$name" | sha256sum | cut -d' ' -f1)"
    if [[ "$got" == "$want" ]]; then echo "OK       $name"; else echo "MISMATCH $name ($got)"; bad=1; fi
  done <<'EOF'
model.py 16482846c838318be4c94a2dbe02121bc108479d1cd94309ac088e58b7400454
train.py 3dfe542abc72bdaf25489bc8b41371cb1a9c50ca9df2ddd5a08331de16b7e666
attention_sinks.py 53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d
muon.py 1e97ad21b7f2473c1d753e683c027f2f452baf9820fb54d7681c643bf16e57d8
sampled_softmax.py 9035028cd44ac39a2a94bcbec9f278f4c354b4725d4271033d250c3c086cb11e
scripts/train.sh b172b9c487628e15b076e2bdee3d70f1afa36c00ca068c75dc5645993758525b
inference.py 3c92d0df30ffbd71b110c0e939154e242f38eacb228cef8ee2aa92e1599860d8
EOF
  (( bad == 0 )) || die "the team code is not v1.0.2 + team_code_step1.patch"
}

check_gpu() {
  say "GPU check"
  local name; name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  local count; count="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
  echo "GPU: $name (count $count); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  [[ "$name" == *"RTX 3090"* ]] || die "this instance is not an RTX 3090 (the protocol requires one)"
  nvidia-smi -q > "$OUT/env/nvidia_smi_q.txt"
}

cmd_setup() {
  say "apt packages (git, tmux, python3.12-venv)"
  if command -v apt-get >/dev/null; then
    local SUDO=""; [[ "$(id -u)" == 0 ]] || SUDO="sudo"
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq git tmux python3.12 python3.12-venv >/dev/null
  fi
  command -v python3.12 >/dev/null || die "python3.12 not found: rent an Ubuntu 24.04 image (see the email)"
  check_gpu
  say "disk space"; df -h "$HOME_DIR" | tee "$OUT/env/df.txt"
  local free_gb; free_gb="$(df -BG --output=avail "$HOME_DIR" | tail -1 | tr -dc 0-9)"
  (( free_gb >= 60 )) || die "less than 60 GB free; rent at least 100 GB of disk"

  say "clones"
  [[ -f "$PATCH" ]] || die "copy team_code_step1.patch to $PATCH first"
  [[ "$(sha256sum "$PATCH" | cut -d' ' -f1)" == "$PATCH_SHA" ]] || die "team_code_step1.patch has the wrong SHA256"
  if [[ ! -d "$REF" ]]; then git clone -q --branch v1.1.0 "$REPO" "$REF"; fi
  if [[ ! -d "$TEAM" ]]; then
    git clone -q --branch v1.0.2 "$REPO" "$TEAM"
    (cd "$TEAM" && git apply "$PATCH")
  fi
  echo "ref110 commit: $(git -C "$REF" rev-parse HEAD)   team base commit: $(git -C "$TEAM" rev-parse HEAD)"
  check_team_code

  say "install (official scripts/install.sh: torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger 0.8.4)"
  if [[ ! -x "$PY" ]]; then (cd "$TEAM" && bash scripts/install.sh); fi
  (cd "$TEAM" && "$PY" -m pip freeze > "$OUT/env/pip_freeze_train.txt")
  "$PY" -c 'import sys,torch,flash_attn; print("python", sys.version.split()[0], "torch", torch.__version__, "flash_attn", flash_attn.__version__, torch.cuda.get_device_name(0))' | tee "$OUT/env/versions.txt"
  uname -a > "$OUT/env/uname.txt"

  say "starter checks and unit tests (CPU)"
  (cd "$TEAM" && python3 scripts/check_starter.py && python3 scripts/verify_artifacts.py --checkpoints none \
     && "$PY" -m unittest discover -s tests 2>&1 | tail -3)
  say "SETUP DONE. Next: RUN=$RUN bash ~/vast_step4.sh $([[ $RUN == control ]] && echo rescore || echo data)"
}

cmd_data() {
  [[ "$RUN" != control ]] || die "RUN=control does not need the training corpus"
  cd "$TEAM"
  if [[ ! -f "$DATA/metadata.json" ]]; then
    say "preparing the full corpus (CPU and network, about 2-3 h; run this inside tmux)"
    "$PY" -u prepare_data.py --out-dir "$DATA" 2>&1 | tee "$OUT/prepare.log"
  fi
  say "CPU validation of the prepared data"
  CUDA_VISIBLE_DEVICES="" "$PY" -u train.py --data-dir "$DATA" --validate-data-only 2>&1 | tail -5
  say "byte parity with the supplied control (baselines/3b/data.sha256 from v1.1.0)"
  (cd "$DATA" && sha256sum --check "$REF/baselines/3b/data.sha256") | tee "$OUT/data_sha256_check.txt"
  say "DATA DONE. Next: RUN=$RUN bash ~/vast_step4.sh rescore"
}

cmd_rescore() {
  say "download the supplied v1.1.0 control checkpoint (1.4 GB)"
  (cd "$REF" && python3 scripts/download_checkpoints.py --checkpoint 3b && python3 scripts/verify_artifacts.py --checkpoints 3b)
  local got; got="$(sha256sum "$REF/baselines/3b/final_l3_mix.pt" | cut -d' ' -f1)"
  [[ "$got" == "$CONTROL_SHA" ]] || die "control checkpoint SHA256 mismatch ($got)"
  say "re-score with the team evaluator (BF16, batch 20, frozen val_l2.bin)"
  (cd "$TEAM" && CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate_loss.py \
     --checkpoint "$REF/baselines/3b/final_l3_mix.pt" --data-dir baselines/validation \
     --batch-size 20 --dtype bf16 --out "$OUT/control_rescore.json")
  "$PY" - "$OUT/control_rescore.json" "$CONTROL_CE" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); ref = float(sys.argv[2]); d = r["loss"] - ref
print(f"control re-score CE {r['loss']:.10f} | supplied {ref:.10f} | difference {d:+.6f}")
print("WITHIN 0.001: OK" if abs(d) <= 0.001 else "DIFFERENCE > 0.001: report this to the coordinator at once, before drawing any conclusion")
EOF
  say "RESCORE DONE. Next: RUN=$RUN bash ~/vast_step4.sh $([[ $RUN == control ]] && echo bench || echo train)"
}

launch_tmux() {  # $1 = extra train.sh arguments
  command -v tmux >/dev/null || die "tmux missing (run setup)"
  tmux has-session -t train 2>/dev/null && die "a tmux session 'train' already exists (tmux attach -t train)"
  check_gpu; check_team_code
  cd "$TEAM"
  tmux new-session -d -s train "cd '$TEAM' && GPU_ID=0 OUT_DIR='$RUN_DIR' DATA_DIR='$DATA' PLE_BIGRAM_DIM=$DIM SEED=$SEED bash scripts/train.sh $1; echo; echo 'train.sh exited'; exec bash"
  sleep 5
  say "started in tmux session 'train' (RUN=$RUN, ple_bigram_dim=$DIM, seed=$SEED)."
  echo "Watch:   tmux attach -t train   (detach with Ctrl-b then d; closing SSH does NOT stop it)"
  echo "Status:  RUN=$RUN bash ~/vast_step4.sh status"
}

cmd_train() {
  [[ "$RUN" != control ]] || die "RUN=control does not train"
  [[ -f "$TEAM/$DATA/metadata.json" ]] || die "run the data step first"
  [[ -f "$OUT/control_rescore.json" ]] || die "run the rescore step first"
  launch_tmux ""
}

cmd_resume() {
  [[ "$RUN" != control ]] || die "RUN=control does not train"
  [[ -f "$TEAM/$RUN_DIR/latest.pt" ]] || die "no $RUN_DIR/latest.pt to resume from"
  launch_tmux "--resume $RUN_DIR/latest.pt"
  echo "Remember to report this resume and the replayed updates."
}

cmd_status() {
  cd "$TEAM"
  echo "status: $(cat "$RUN_DIR/status" 2>/dev/null || echo none)"
  tail -n 8 "$RUN_DIR/train.log" 2>/dev/null || true
  nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
}

final_ckpt() {
  if [[ "$RUN" == control ]]; then echo "$REF/baselines/3b/final_l3_mix.pt"; else echo "$TEAM/$RUN_DIR/final_l3_mix.pt"; fi
}

cmd_eval() {
  [[ "$RUN" != control ]] || die "for RUN=control the rescore step is the evaluation"
  local ck; ck="$(final_ckpt)"
  [[ "$(cat "$TEAM/$RUN_DIR/status" 2>/dev/null)" == complete && -f "$ck" ]] || die "the run is not complete yet"
  say "frozen-validation CE of $RUN (BF16, batch 20)"
  (cd "$TEAM" && CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate_loss.py --checkpoint "$ck" \
     --data-dir baselines/validation --batch-size 20 --dtype bf16 --out "$OUT/${RUN}_validation.json")
  "$PY" - "$OUT/${RUN}_validation.json" "$OUT/control_rescore.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); k = json.load(open(sys.argv[2]))
print(f"CE {c['loss']:.10f} at {c['training_tokens']:,} tokens | control re-score on this machine {k['loss']:.10f} | difference {c['loss'] - k['loss']:+.6f}")
print("Do not interpret it yet: the coordinator applies the pre-registered rule with delta = 0.005.")
EOF
}

cmd_bench() {
  local ck; ck="$(final_ckpt)"; [[ -f "$ck" ]] || die "checkpoint not found: $ck"
  say "installing the pinned benchmark harness (requirements-eval.txt)"
  (cd "$TEAM" && "$PY" -m pip install -q -r requirements-eval.txt && "$PY" -m pip freeze > "$OUT/env/pip_freeze_eval.txt")
  say "full benchmark suite, no --limit (HellaSwag, PIQA, ARC-Easy, ARC-Challenge)"
  (cd "$TEAM" && CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate.py --checkpoint "$ck" \
     --data-dir baselines/validation --batch-size 8 --out "$OUT/${RUN}_benchmarks.json") 2>&1 | tee "$OUT/${RUN}_benchmarks.log"
}

cmd_collect() {
  cd "$TEAM"
  local files=("$OUT")
  if [[ "$RUN" != control ]]; then
    for f in metrics.jsonl train.log status job.log; do [[ -f "$RUN_DIR/$f" ]] && files+=("$TEAM/$RUN_DIR/$f"); done
    [[ -f "$RUN_DIR/final_l3_mix.pt" ]] && sha256sum "$RUN_DIR/final_l3_mix.pt" | tee "$OUT/final_checkpoint.sha256"
  fi
  tar -czf "$HOME_DIR/step4_$RUN.tar.gz" "${files[@]}" 2>/dev/null
  say "SHA256 (put these in your report)"
  sha256sum "$HOME_DIR/step4_$RUN.tar.gz" "${files[@]:1}" 2>/dev/null || true
  echo "Download step4_$RUN.tar.gz AND (for training runs) $TEAM/$RUN_DIR/final_l3_mix.pt to your PC before destroying the instance."
}

case "${1:-}" in
  setup) cmd_setup ;; data) cmd_data ;; rescore) cmd_rescore ;; train) cmd_train ;;
  resume) cmd_resume ;; status) cmd_status ;; eval) cmd_eval ;; bench) cmd_bench ;;
  collect) cmd_collect ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
