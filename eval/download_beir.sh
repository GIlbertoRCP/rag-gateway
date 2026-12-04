#!/usr/bin/env sh
set -eu

DATASET="${1:-scifact}"
OUT_DIR="eval/datasets"
URL="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/${DATASET}.zip"

mkdir -p "$OUT_DIR"
echo "Downloading BEIR dataset '${DATASET}' from ${URL}..."
curl -fsSL "$URL" -o "${OUT_DIR}/${DATASET}.zip"
unzip -q -o "${OUT_DIR}/${DATASET}.zip" -d "$OUT_DIR"
rm -f "${OUT_DIR}/${DATASET}.zip"
echo "Ready: ${OUT_DIR}/${DATASET}/ (corpus.jsonl, queries.jsonl, qrels/test.tsv)"
