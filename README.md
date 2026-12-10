# আমার ভাষা · Amar Bhasha

**Does a computer treat Bengali as fairly as English?** Amar Bhasha measures it, from Kolkata, Paschimbanga.

Paschimbanga gave Bengali its printed form. The first book printed with Bengali movable type, Halhed's *A Grammar of the Bengal Language*, came off a press at **Hooghly in 1778**, with type cut by Charles Wilkins and the Bengali craftsman **Panchanan Karmakar**. **Ishwar Chandra Vidyasagar** of Birsingha, Medinipur, gave every Bengali child the alphabet primer *Barnaparichay* (1855). **Rabindranath Tagore** of Jorasanko, Kolkata, carried the language to the world.

Today, Bengali text reaches language models through a *tokenizer*, which cuts text into pieces before the model sees it. The more pieces a sentence needs, the more memory, time and money it costs. This project measures that cost for Bengali, finds where it comes from, and works on fixes.

## Phase 1 result: the Bengali token tax

The same 1,012 sentences (FLORES-200 devtest), professionally translated into each language, were run through the tokenizers of 16 widely used open models.

- **Tax** = tokens needed for the language ÷ tokens needed for the same text in English. 1.00× means equal treatment.
- **Clusters cut** = share of Bengali letter-clusters (যুক্তাক্ষর and letters with vowel signs, such as ক্ষ, ঙ্গ, মি) that are split across two or more tokens.

| Tokenizer | Vocabulary | **Bengali** | Clusters cut | Hindi | Tamil |
|---|---:|---:|---:|---:|---:|
| IndicBERT v2 (IIT Madras) | 250,000 | **1.01×** | 3.4% | 1.17× | 1.05× |
| BLOOM (BigScience) | 250,680 | **1.18×** | 9.8% | 1.28× | 1.28× |
| Gemma 3 (Google) ¹ | 262,145 | **1.21×** | 6.6% | 1.31× | 1.47× |
| NLLB-200 (Meta) | 256,204 | **1.28×** | 11.3% | 1.21× | 1.42× |
| Sarvam-1 (Sarvam, India) | 68,096 | **1.28×** | 10.9% | 1.14× | 1.16× |
| XLM-RoBERTa (Meta) | 250,002 | **1.37×** | 10.1% | 1.25× | 1.35× |
| gpt-oss / GPT-4o (OpenAI, o200k) | 200,019 | **1.70×** | 22.8% | 1.57× | 1.98× |
| DeepSeek-V3 | 128,815 | **2.02×** | 31.7% | 2.80× | 3.07× |
| Mistral Nemo (Tekken) | 131,072 | **2.05×** | 32.5% | 1.80× | 2.18× |
| Mistral Small 3.1, Hugging Face file ² | 131,072 | **2.86×** | 59.5% | 2.76× | 3.41× |
| Qwen 2.5 / Qwen 3 (Alibaba) | 151,665 | **5.03×** | 59.5% | 4.42× | 6.11× |
| Llama 3.1 (Meta) ¹ | 128,256 | **5.76×** | 70.9% | 2.52× | 7.65× |
| Phi-4 (Microsoft) / GPT-4 (OpenAI, cl100k) | 100,352 | **5.80×** | 71.0% | 4.76× | 7.64× |

¹ Gated on Hugging Face; the tokenizer copies published by Unsloth were used.
² Mistral's official tokenizer for this model gives 2.05×, the same as Mistral Nemo. See the finding below.
Qwen 2.5 and Qwen 3 gave identical counts, as did Phi-4 and GPT-4's cl100k, and gpt-oss and GPT-4o's o200k. The cluster-cut figure for the OpenAI rows is from the Hugging Face files of Phi-4 and gpt-oss.

**What it means:** on Llama 3.1, Qwen or GPT-4-era tokenizers, a Bengali sentence costs **5 to 6 times** as many tokens as the same sentence in English, and most Bengali letter-clusters are broken apart. The word **পশ্চিমবঙ্গ** is 14 tokens for Llama 3.1, 1 token for IndicBERT v2.

Run `python scripts/measure.py` to reproduce; raw numbers are in [`results/token_tax.json`](results/token_tax.json).

## Where the tax comes from

Before a tokenizer applies its vocabulary, a word-splitting pattern cuts text into words. In Llama 3, Qwen and GPT-4's cl100k the pattern treats a word as a run of `\p{L}` (Unicode letters). Bengali vowel signs (া ি ী ু ূ ে ৈ ো ৌ) and the hasanta (্) are Unicode **marks** (`\p{M}`), not letters, so words are cut before every vowel sign:

```
ভাষা  →  ভ | াষ | া          (Llama 3.1, Qwen 3)
ভাষা  →  ভাষা                (Gemma 3, IndicBERT v2)
```

OpenAI's newer o200k pattern and Mistral's Tekken pattern include `\p{M}`. For Llama 3.1 and Qwen 3, adding `\p{M}` to the pattern alone changes almost nothing (−0.1% and 0.0%): their vocabularies have almost no Bengali pieces to join up. The fix for those models has to be in the vocabulary as well.

## Finding: Mistral Small's Hugging Face tokenizer file and Indian languages

For **Mistral Small 24B (2501)** and **Mistral Small 3.1 (2503)**, the `tokenizer.json` in the Hugging Face model repository uses a word pattern without `\p{M}`, while Mistral's official `tekken.json` in the same repository includes it. Compared sentence by sentence with Mistral's own library (`mistral-common` 1.13.1):

| Language | Official tokens | `tokenizer.json` tokens | Difference | Identical sentences |
|---|---:|---:|---:|---:|
| English | 27,827 | 27,827 | +0.0% | 1012 / 1012 |
| **Bengali** | 57,089 | 79,472 | **+39.2%** | **0 / 1012** |
| Hindi | 50,001 | 76,815 | +53.6% | 0 / 1012 |
| Tamil | 60,618 | 94,974 | +56.7% | 0 / 1012 |
| Thai | 66,055 | 80,038 | +21.2% | 0 / 1012 |

Ministral 8B (2410) has matching files (0.0% difference in every language).

**Status, stated plainly:** the mismatch itself is already known ([Hugging Face discussion #84](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84)), and `transformers` 5.27 loads Mistral's official tokenizer for this model by default, so a normal `transformers` user gets the correct Bengali tokens (checked: 1012 / 1012 identical). Earlier reports described the mismatch through digits, code and English-style text, where the difference is small (for example [unsloth-zoo PR #2244](https://github.com/unslothai/unsloth-zoo/pull/2244)). We found no earlier report of its size for Indian languages: every sentence changed and 39–57% more tokens. Any tool that reads `tokenizer.json` directly still gets the wrong tokens for Bengali.

Scripts: `scripts/mistral_check.py`, `scripts/hf_default_check.py`, `scripts/regexfix.py`.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./fetch.sh                      # FLORES-200 and the public tokenizer files (not stored in this repo)
python scripts/measure.py       # the token-tax table
python scripts/mistral_check.py # official vs Hugging Face Mistral tokenizers
```

Measured on 10 December 2026 with `tokenizers` 0.23.3, `tiktoken` 0.14.0, `mistral-common` 1.13.1 and `transformers` 5.27.0.

## Limits

- Token counts only. The time and memory cost on a GPU has not been measured yet.
- FLORES-200 is one professional translation of English news-style text; it is not native Bengali writing. A second test set from Paschimbanga's own writing is planned.
- The cluster-cut figure is computed from the character offsets each tokenizer reports, and is not available for the tiktoken rows.

## Prior work

Petrov, La Malfa, Torr and Bibi showed in 2023 that tokenizers treat languages unequally (*Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023), also using FLORES-200. Amar Bhasha focuses on Bengali, covers the 2025–26 generation of models, measures broken letter-clusters, and traces the cause to the word-splitting pattern.

## Next

1. A Bengali test set from Paschimbanga's own writing (public-domain works of Rabindranath Tagore).
2. GPU timing and memory: what the tax costs in practice.
3. Fixes: report findings to model and tool maintainers, and test Bengali vocabulary extensions.

## Licence

Code: MIT, see [LICENSE](LICENSE). FLORES-200 is CC BY-SA 4.0 and is downloaded by `fetch.sh`, not redistributed here. Tokenizer files belong to their publishers.

---

Sankur Kundu · Kolkata, Paschimbanga
