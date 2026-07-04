#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

set -a
. ./.env
set +a

mkdir -p \
  "${HF_HOME}" \
  "${TRANSFORMERS_CACHE}" \
  "${SENTENCE_TRANSFORMERS_HOME}" \
  "${NLTK_DATA}" \
  "Textbooks/uploads" \
  "data/cleaned" \
  "data/chunks"

if [ ! -f ".assets_ready" ]; then
  python download_assets.py
fi

python extract_text.py
python chunk_text.py
python embed_and_index.py
