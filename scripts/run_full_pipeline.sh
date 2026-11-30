#!/usr/bin/env bash
# Full server pipeline: set up, download, extract, train, evaluate, export,
# commit and push. Every link the pipeline needs is in the LINKS block below.
#
# Usage (from anywhere; run inside tmux, the extraction step takes hours):
#   bash scripts/run_full_pipeline.sh                # every stage, in order
#   bash scripts/run_full_pipeline.sh extract train  # only these stages
#   bash scripts/run_full_pipeline.sh pilot          # quick 3-subject check first
#
# Stages: setup download prepare extract windows train experiments export commit
# (plus "pilot", which is never part of the default run).
#
# Environment overrides (all optional):
#   UTA_DRIVE_FOLDER_URL  Google Drive folder of the UTA-RLDD zips (default below)
#   KAGGLE_USERNAME / KAGGLE_KEY  enable the Kaggle mirror if Drive fails
#   WORKERS               extraction processes (default: CPU cores - 1)
#   CHECKSUMS=0           skip SHA-256 of every video in the manifests (faster)
#   NO_PUSH=1             commit but do not push
#
# The original NTHU-DDD videos cannot be downloaded by script: NTHU CV Lab
# sends them after you sign their license (NTHU_LICENSE_URL). Copy them to
# data/raw/nthu-ddd-video/videos/<subject>/<scenario>/<behavior>.avi (with the
# *_drowsiness.txt label files). Without them the pipeline trains on UTA-RLDD
# alone and the night target (Spec 5) stays NOT MEASURED.

set -euo pipefail

# ----------------------------------------------------------------- LINKS -----
# UTA Real-Life Drowsiness Dataset (60 subjects, 180 videos, ~111 GB).
UTA_SITE_URL="https://sites.google.com/view/utarldd/home"
# Drive folder linked from the UTA site (listing verified 2026-10-21: the ten
# fold zips below). If Google moves them, open UTA_SITE_URL, copy the current
# folder link and rerun with UTA_DRIVE_FOLDER_URL=<link>.
UTA_DRIVE_FOLDER_URL="${UTA_DRIVE_FOLDER_URL:-https://drive.google.com/drive/folders/1d_QwgpMXnLY_FmLYXDn7TLcw0D-svXEl}"
# Google Drive file ID of each fold zip in that folder.
UTA_ZIPS=(
  "Fold1_part1.zip 16x8afSOwfbdGAjUbfRFvwGj1ie8Lf5Do"
  "Fold1_part2.zip 1qPoJ06jeznytP_BGJ25hxdQy7eYTTjyk"
  "Fold2_part1.zip 12uVMVLv_kRXzQb4QDdru9RK3G9hzfpPQ"
  "Fold2_part2.zip 1nYGUpqE3x5ZeRLgDeMlUN4K_ccPjM2pe"
  "Fold3_part1.zip 1-JhE5TfkNyr4UbQk6PSkkpI7z-SChkWS"
  "Fold3_part2.zip 1LZU5KfJkFMj2pIkGwb3RjHDazoUfxSYQ"
  "Fold4_part1.zip 1IYKdrjvawf90bG_cfeoWA4rZSymllFbD"
  "Fold4_part2.zip 1zJlASBwABBgVSULQLiia0R_Eqar8_B3D"
  "Fold5_part1.zip 16w30wEgcAbaUr4gx9o4sl_2TbIunD5yA"
  "Fold5_part2.zip 1loOQE1-hoNM5dIOjXHI2Ss5NjjoPZcX6"
)
# Third-party Kaggle mirror, used only if Drive fails (needs a Kaggle API token).
UTA_KAGGLE_DATASET="rishab260/uta-reallife-drowsiness-dataset"
UTA_KAGGLE_URL="https://www.kaggle.com/datasets/${UTA_KAGGLE_DATASET}"
# Original paper (cite when publishing results).
UTA_PAPER_URL="https://arxiv.org/abs/1904.07312"
# NTHU-DDD original videos: license request page of the NTHU CV Lab.
NTHU_LICENSE_URL="http://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/"
# MediaPipe face model: URL and SHA-256 live in configs/default.yaml
# (landmarks.model_url), fetched by scripts/download_models.py.
FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
# Where results are pushed.
REPO_URL="https://github.com/7assanSWE/WakeLens.git"
BRANCH="claude/sharp-davinci-jtgt7v"
# -----------------------------------------------------------------------------

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
UTA_RAW="data/raw/uta-rldd"
UTA_VIDEOS="$UTA_RAW/videos"
NTHU_VIDEOS="data/raw/nthu-ddd-video/videos"
LOG_DIR="data/processed/logs"
WORKERS="${WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
CHECKSUMS="${CHECKSUMS:-1}"
mkdir -p "$LOG_DIR"

log() { printf '\n\033[1m[%s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
run() { log "$*"; uv run python "$@" 2>&1 | tee -a "$LOG_DIR/pipeline.log"; }

have_nthu() {
  [ -d "$NTHU_VIDEOS" ] && [ -n "$(find "$NTHU_VIDEOS" -type f \( -iname '*.avi' -o -iname '*.mp4' -o -iname '*.mov' \) -print -quit)" ]
}
show_csv() {
  uv run python -c "import sys, pandas as pd; pd.set_option('display.width', 200); print(pd.read_csv(sys.argv[1]).to_string(max_cols=14))" "$1"
}
main_dataset() { if have_nthu; then echo pooled_nthu_uta; else echo uta_rldd; fi; }

# Count subject folders holding a 0/5/10 video in each Fold* folder.
check_uta_layout() {
  local folds subjects
  folds=$(find "$UTA_VIDEOS" -mindepth 1 -maxdepth 1 -type d -iname 'Fold*' | wc -l)
  subjects=$(find "$UTA_VIDEOS" -mindepth 3 -maxdepth 3 -type f \
    \( -iname '0.*' -o -iname '5.*' -o -iname '10.*' \) -printf '%h\n' | sort -u | wc -l)
  echo "UTA-RLDD: $folds fold folders, $subjects subjects with videos"
  [ "$folds" -ge 5 ] && [ "$subjects" -ge 60 ]
}

# Move every Fold* folder found anywhere under $1 to $UTA_VIDEOS.
collect_folds() {
  mkdir -p "$UTA_VIDEOS"
  find "$1" -mindepth 1 -type d -iname 'Fold*_part*' -prune -print0 |
    while IFS= read -r -d '' dir; do
      if [ "$(dirname "$dir")" = "$UTA_VIDEOS" ]; then continue; fi
      if [ -e "$UTA_VIDEOS/$(basename "$dir")" ]; then
        cp -rn "$dir"/. "$UTA_VIDEOS/$(basename "$dir")"/ && rm -rf "$dir"
      else
        mv "$dir" "$UTA_VIDEOS"/
      fi
    done
}

stage_setup() {
  log "Setup"
  command -v uv >/dev/null || die "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"
  command -v unzip >/dev/null || die "unzip missing: sudo apt-get install -y unzip"
  python3 -c "import ctypes; ctypes.CDLL('libEGL.so.1')" 2>/dev/null ||
    die "libEGL missing (MediaPipe needs it): sudo apt-get install -y libegl1 libgles2"
  local free_gb
  free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free_gb" -ge 150 ] || log "WARNING: ${free_gb} GB free; plan for ~150 GB (videos ~111 GB + one zip + features)"
  git fetch origin "$BRANCH" && git checkout "$BRANCH" && git pull --ff-only origin "$BRANCH"
  uv sync
  log "Face model: $FACE_MODEL_URL"
  uv run python scripts/download_models.py
}

# Download one zip, unzip it, delete it: peak disk use stays near the
# videos' size (~111 GB) instead of zips + videos (~222 GB). Finished parts
# leave a .done marker, so a rerun resumes where it stopped.
fetch_uta_zip() {
  local name="$1" id="$2" zips="$UTA_RAW/zips"
  local marker="$zips/${name%.zip}.done"
  if [ -f "$marker" ]; then log "$name already unpacked"; return; fi
  if [ -f "$zips/$name" ] && unzip -tq "$zips/$name" >/dev/null 2>&1; then
    log "$name already downloaded"
  else
    log "Downloading $name"
    uvx gdown --continue --retries 5 --timeout 300 "https://drive.google.com/uc?id=$id" -O "$zips/$name" ||
      return 1
  fi
  unzip -tq "$zips/$name" >/dev/null || { rm -f "$zips/$name"; die "$name is corrupt; rerun to download it again"; }
  log "Unzipping $name"
  rm -rf "$UTA_RAW/unzipped" && mkdir -p "$UTA_RAW/unzipped"
  unzip -q -n "$zips/$name" -d "$UTA_RAW/unzipped"
  collect_folds "$UTA_RAW/unzipped"
  rm -rf "$UTA_RAW/unzipped" "${zips:?}/${name:?}"
  touch "$marker"
}

stage_download() {
  if [ -d "$UTA_VIDEOS" ] && check_uta_layout; then
    log "UTA-RLDD already in $UTA_VIDEOS"
  else
    log "Downloading UTA-RLDD (10 zips, ~111 GB) from $UTA_DRIVE_FOLDER_URL"
    mkdir -p "$UTA_RAW/zips"
    local entry failed=()
    # Drive's quota is per file: try every zip, then report the blocked ones.
    for entry in "${UTA_ZIPS[@]}"; do
      # shellcheck disable=SC2086
      fetch_uta_zip $entry || failed+=("${entry%% *}")
    done
    if [ "${#failed[@]}" -gt 0 ]; then
      log "Google Drive refused: ${failed[*]} (per-file download quota; it resets within 24 h)."
      if [ -n "${KAGGLE_USERNAME:-}" ] || [ -f ~/.kaggle/kaggle.json ]; then
        log "Falling back to the Kaggle mirror: $UTA_KAGGLE_URL"
        uvx kaggle datasets download -d "$UTA_KAGGLE_DATASET" -p "$UTA_RAW/zips" --unzip
        collect_folds "$UTA_RAW/zips"
      else
        die "Rerun this stage in a few hours (finished parts are kept), or download ${failed[*]} in a browser into $UTA_RAW/zips/ and rerun, or get the current link from $UTA_SITE_URL, or set KAGGLE_USERNAME/KAGGLE_KEY for $UTA_KAGGLE_URL"
      fi
    fi
    check_uta_layout || die "UTA-RLDD is incomplete in $UTA_VIDEOS (expected 5 folds, 60 subjects). Check the download against $UTA_SITE_URL"
    log "UTA-RLDD ready in $UTA_VIDEOS"
  fi
  if have_nthu; then
    log "NTHU-DDD videos found in $NTHU_VIDEOS"
  else
    log "NTHU-DDD videos not found in $NTHU_VIDEOS: request them at $NTHU_LICENSE_URL. Continuing with UTA-RLDD only."
  fi
}

stage_pilot() {
  log "Pilot: 3 UTA subjects, first 5 minutes"
  run scripts/prepare_uta_rldd.py --subjects 01 02 13 --overwrite
  run scripts/extract_dataset.py --dataset uta_rldd --max-seconds 300 --workers "$WORKERS"
  run scripts/run_windows.py --dataset uta_rldd --overwrite
  show_csv data/processed/uta_rldd/extraction_summary.csv
  log "Check failure_rate (low), fps (real values) and skipped sessions in data/processed/uta_rldd/windows.meta.json."
  # The capped pilot output must not be reused by the full run.
  rm -rf data/processed/uta_rldd
}

stage_prepare() {
  local flag=()
  [ "$CHECKSUMS" = 1 ] && flag=(--checksums)
  run scripts/prepare_uta_rldd.py --overwrite "${flag[@]}"
  if have_nthu; then run scripts/prepare_nthu_video.py --overwrite "${flag[@]}"; fi
}

stage_extract() {
  run scripts/extract_dataset.py --dataset uta_rldd --workers "$WORKERS"
  if have_nthu; then run scripts/extract_dataset.py --dataset nthu_video --workers "$WORKERS"; fi
  uv run python - <<'EOF'
import pandas as pd
from pathlib import Path
for name in ("uta_rldd", "nthu_video"):
    path = Path("data/processed") / name / "extraction_summary.csv"
    if path.is_file():
        s = pd.read_csv(path)
        print(f"{name}: {len(s)} sessions, mean face-detection failure "
              f"{s['failure_rate'].mean():.1%}, {int(s['low_confidence'].sum())} low-confidence")
        if s["failure_rate"].mean() > 0.3:
            raise SystemExit(f"{name}: face detection fails on >30% of frames; inspect before training")
EOF
}

stage_windows() {
  run scripts/run_windows.py --dataset uta_rldd --overwrite
  if have_nthu; then
    run scripts/run_windows.py --dataset nthu_video --overwrite
    run scripts/pool_windows.py --name pooled_nthu_uta --overwrite
  fi
}

stage_train() {
  local ds
  ds=$(main_dataset)
  run scripts/run_cv.py --dataset "$ds"
  run scripts/spec_report.py --dataset "$ds"
  cat "reports/$ds/cv/spec_compliance.md"
}

stage_experiments() {
  local exps=(C_uta_rldd)
  if have_nthu; then
    exps+=(B_nthu_video D_transfer_nthu_to_uta D_transfer_uta_to_nthu D_pooled)
  fi
  if [ -f data/processed/nthu_ddd/windows.parquet ]; then exps+=(A_baseline_audited); fi
  for e in "${exps[@]}"; do
    run scripts/run_experiment.py "configs/experiments/$e.yaml"
    run scripts/spec_report.py --experiment "$e"
  done
  show_csv reports/experiments/summary.csv
}

stage_export() {
  local ds threshold
  ds=$(main_dataset)
  run scripts/run_export.py --dataset "$ds"
  run scripts/run_quantize_check.py --dataset "$ds" --windows all
  uv run python - "$ds" <<'EOF' || die "an exported model failed the parity check; not deploying it"
import sys, pandas as pd
report = pd.read_csv(f"reports/{sys.argv[1]}/quantization_check.csv")
failed = report.loc[~report["passes"].astype(bool), "model"].tolist()
sys.exit(f"failed: {failed}" if failed else 0)
EOF
  threshold=$(uv run python -c "import json;print(round(json.load(open('reports/$ds/cv/final_model.json'))['threshold'],3))")
  sed -i "s/^    score_threshold: [0-9.]*/    score_threshold: $threshold/" configs/default.yaml
  log "evaluation.window_alert.score_threshold set to $threshold (tuned by cross-validation)"
}

stage_commit() {
  local ds
  ds=$(main_dataset)
  if ! grep -q "data/exported/$ds/\*.npz" .gitignore; then
    printf '\n# Exports of the cross-validated %s model (numbers only, no faces).\n!data/exported/%s/\ndata/exported/%s/*\n!data/exported/%s/*.npz\n' \
      "$ds" "$ds" "$ds" "$ds" >> .gitignore
  fi
  git add .gitignore configs/default.yaml "data/exported/$ds"
  for dir in reports/pooled_nthu_uta reports/uta_rldd reports/nthu_video reports/experiments; do
    if [ -d "$dir" ]; then git add "$dir"; fi
  done
  # Raw videos, features and model pickles must never be committed.
  if git diff --cached --name-only | grep -E '^data/(raw|processed|models)/'; then
    die "raw data or features staged; unstage them before committing"
  fi
  git commit -m "results: cross-validated $ds model, experiments and spec compliance report

Data: UTA-RLDD ($UTA_SITE_URL, paper $UTA_PAPER_URL)$(have_nthu && echo " and NTHU-DDD videos ($NTHU_LICENSE_URL)")."
  if [ "${NO_PUSH:-0}" = 1 ]; then
    log "Committed; NO_PUSH=1 so not pushing"
    return
  fi
  local delay=2
  for attempt in 1 2 3 4 5; do
    git push -u origin "$BRANCH" && { log "Pushed to $REPO_URL ($BRANCH)"; return; }
    [ "$attempt" = 5 ] && die "push failed; check your GitHub credentials and run: git push -u origin $BRANCH"
    sleep "$delay"; delay=$((delay * 2))
  done
}

ALL=(setup download prepare extract windows train experiments export commit)
if [ "$#" -eq 0 ]; then STAGES=("${ALL[@]}"); else STAGES=("$@"); fi
for stage in "${STAGES[@]}"; do
  declare -F "stage_$stage" >/dev/null || die "unknown stage '$stage' (choose: ${ALL[*]} pilot)"
  "stage_$stage"
done
log "Done: ${STAGES[*]}"
