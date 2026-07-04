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

exec streamlit run app.py
