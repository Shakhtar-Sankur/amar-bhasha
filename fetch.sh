#!/usr/bin/env bash
# Downloads the test text (FLORES-200, CC BY-SA 4.0) and the public tokenizer files.
# Nothing downloaded here is stored in this repository.
set -euo pipefail
cd "$(dirname "$0")"
UA="amar-bhasha/1.0"
mkdir -p data tok
if [ ! -d data/flores200_dataset ]; then
  curl -sSfL -A "$UA" -o data/flores200.tar.gz https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
  tar -xzf data/flores200.tar.gz -C data
fi
# Llama and Gemma are gated on Hugging Face; the copies published by Unsloth are used.
for r in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B deepseek-ai/DeepSeek-V3 microsoft/phi-4 bigscience/bloom \
         sarvamai/sarvam-1 unsloth/Llama-3.1-8B-Instruct unsloth/gemma-3-4b-it openai/gpt-oss-20b \
         mistralai/Mistral-Nemo-Instruct-2407 FacebookAI/xlm-roberta-base facebook/nllb-200-distilled-600M \
         unsloth/Mistral-Small-3.1-24B-Instruct-2503 ai4bharat/IndicBERTv2-MLM-only; do
  out="tok/$(echo "$r" | tr / _).json"
  [ -f "$out" ] || curl -sSfL -A "$UA" -o "$out" "https://huggingface.co/$r/resolve/main/tokenizer.json"
done
# Official Mistral files (tekken.json) next to the Hugging Face conversions (tokenizer.json).
for r in Mistral-Small-24B-Instruct-2501 Mistral-Small-3.1-24B-Instruct-2503 Ministral-8B-Instruct-2410; do
  for f in tekken.json tokenizer.json; do
    out="tok/mistralai_${r}_${f}"
    [ -f "$out" ] || curl -sSfL -A "$UA" -o "$out" "https://huggingface.co/mistralai/$r/resolve/main/$f"
  done
done
# The fix proposed in Hugging Face pull request #84 for Mistral Small 3.1.
out="tok/mistral31_pr84_tokenizer.json"
[ -f "$out" ] || curl -sSfL -A "$UA" -o "$out" "https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/refs%2Fpr%2F84/tokenizer.json"
# Bengali Wikipedia (CC BY-SA 4.0), for the Paschimbanga test set and the phase 3 learning text.
mkdir -p data/bnwiki
for f in train-00000-of-00002 train-00001-of-00002; do
  [ -f "data/bnwiki/$f.parquet" ] || curl -sSfL -A "$UA" -o "data/bnwiki/$f.parquet" "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.bn/$f.parquet"
done
echo "done: $(ls tok | wc -l) tokenizer files"
