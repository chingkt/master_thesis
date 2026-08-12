#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
LATEX_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$LATEX_DIR/.." && pwd)
SOURCE_DIR="$PROJECT_DIR/.cache/reproducible_pipeline/07_final/visualizations"
OUTPUT_DIR="$LATEX_DIR/figures/cochrane_pipeline"
PIPELINE_PYTHON=${PIPELINE_PYTHON:-"$PROJECT_DIR/.venv/bin/python"}

if [ ! -x "$PIPELINE_PYTHON" ]; then
  echo "Pipeline Python is not executable: $PIPELINE_PYTHON" >&2
  echo "Set PIPELINE_PYTHON to the project environment's Python executable." >&2
  exit 1
fi

"$PIPELINE_PYTHON" "$PROJECT_DIR/main.py" visualize \
  --config "$PROJECT_DIR/pipeline.toml"

FILES="
01_parse.svg
02_included_only.svg
03_normalize_deduplicate.svg
04_pdf_acquisition.svg
05_who_augmentation.svg
06_mesh_selection.svg
07_final_datasets.svg
pipeline_overview.svg
data_model.svg
03_study_deduplication_logic.svg
06_mesh_selection_logic.svg
"

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Missing generated pipeline visualizations: $SOURCE_DIR" >&2
  exit 1
fi

if [ -n "${CHROME_BIN:-}" ] && [ -x "$CHROME_BIN" ]; then
  chrome=$CHROME_BIN
elif [ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]; then
  chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
elif command -v google-chrome >/dev/null 2>&1; then
  chrome=$(command -v google-chrome)
elif command -v chromium >/dev/null 2>&1; then
  chrome=$(command -v chromium)
else
  echo "Chrome or Chromium is required to refresh the pipeline PNG files." >&2
  echo "Set CHROME_BIN to the browser executable." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
profile_dir=$(mktemp -d "${TMPDIR:-/tmp}/cochrane-visuals.XXXXXX")
trap 'rm -rf "$profile_dir"' EXIT HUP INT TERM

for file in $FILES; do
  source_path="$SOURCE_DIR/$file"
  output_path="$OUTPUT_DIR/${file%.svg}.png"
  if [ ! -f "$source_path" ]; then
    echo "Missing source visualization: $source_path" >&2
    exit 1
  fi

  dimensions=$(sed -n '1s/.*width="\([0-9][0-9]*\)" height="\([0-9][0-9]*\)".*/\1,\2/p' "$source_path")
  if [ -z "$dimensions" ]; then
    echo "Could not read SVG dimensions: $source_path" >&2
    exit 1
  fi
  source_hash=$(shasum -a 256 "$source_path" | cut -d ' ' -f 1)

  file_profile="$profile_dir/${file%.svg}"
  mkdir -p "$file_profile"
  rm -f "$output_path"
  "$chrome" \
    --headless=new \
    --disable-gpu \
    --disable-cache \
    --disk-cache-size=1 \
    --media-cache-size=1 \
    --hide-scrollbars \
    --no-first-run \
    --no-default-browser-check \
    --disable-extensions \
    --disable-component-extensions-with-background-pages \
    --disable-background-networking \
    --disable-component-update \
    --disable-sync \
    --metrics-recording-only \
    --mute-audio \
    --disable-features=OptimizationHints,MediaRouter,Translate,GlobalMediaControls,PaintHolding \
    --virtual-time-budget=3000 \
    --user-data-dir="$file_profile" \
    --window-size="$dimensions" \
    --screenshot="$output_path" \
    "file://$source_path?sha256=$source_hash" >/dev/null 2>&1 &
  chrome_pid=$!

  elapsed=0
  while [ ! -s "$output_path" ] && kill -0 "$chrome_pid" 2>/dev/null; do
    if [ "$elapsed" -ge 30 ]; then
      break
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done

  if [ ! -s "$output_path" ]; then
    kill -9 "$chrome_pid" 2>/dev/null || true
    wait "$chrome_pid" 2>/dev/null || true
    echo "Timed out while rendering: $source_path" >&2
    exit 1
  fi

  # Managed Chrome installations may leave background services running after
  # --screenshot completes. The PNG is atomic by this point; stop this isolated
  # browser profile so one figure cannot stall the thesis build.
  sleep 1
  kill "$chrome_pid" 2>/dev/null || true
  sleep 1
  kill -9 "$chrome_pid" 2>/dev/null || true
  wait "$chrome_pid" 2>/dev/null || true
done
