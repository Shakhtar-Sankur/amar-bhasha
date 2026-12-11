# আমার ভাষা · Amar Bhasha

**Does a computer treat Bengali as fairly as English?** Amar Bhasha measures it, from Kolkata, Paschimbanga.

Paschimbanga gave Bengali its printed form. The first book printed with Bengali movable type, Halhed's *A Grammar of the Bengal Language*, came off a press at **Hooghly in 1778**, with type cut by Charles Wilkins and the Bengali craftsman **Panchanan Karmakar**. **Ishwar Chandra Vidyasagar** of Birsingha, Medinipur, gave every Bengali child the alphabet primer *Barnaparichay* (1855). **Rabindranath Tagore** of Jorasanko, Kolkata, carried the language to the world.

Today, Bengali text reaches language models through a *tokenizer*, which cuts text into pieces before the model sees it. The more pieces a sentence needs, the more memory, time and money it costs. This project measures that cost for Bengali, finds where it comes from, and works on fixes.

**Read the story in plain language: [STORY.md](STORY.md).**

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

**A fix already exists.** Mistral's own team opened [pull request #84](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84) on 10 November 2025 to replace the pattern with the one from `tekken.json`; at the time of writing it is marked ready to merge but not merged. A Mistral engineer noted there a discrepancy for "less than a 1% of tokens", which holds for English-style text. Checked against Mistral's official tokenizer:

| Text | Current `tokenizer.json` | `tokenizer.json` from PR #84 |
|---|---|---|
| English (FLORES) | +0.0%, 1012 / 1012 identical | 1012 / 1012 identical |
| Bengali (FLORES) | **+39.2%, 0 / 1012 identical** | **1012 / 1012 identical** |
| Bengali, Tagore's *Golpoguccho* | **+29.6%, 60 / 2,113 paragraphs identical** | **2,113 / 2,113 identical** |
| Hindi (FLORES) | +53.6%, 0 / 1012 identical | 1012 / 1012 identical |
| Tamil (FLORES) | +56.7%, 0 / 1012 identical | 1012 / 1012 identical |
| Thai (FLORES) | +21.2%, 0 / 1012 identical | 1012 / 1012 identical |

Merging PR #84 would fix Bengali completely for this model. These numbers were posted to the pull request on 10 December 2026 in support of merging it.

Scripts: `scripts/mistral_check.py`, `scripts/mistral_pr84_check.py`, `scripts/hf_default_check.py`, `scripts/regexfix.py`.

## Phase 2: three kinds of Bengali

FLORES-200 is English news translated into Bengali. To check the tax on Bengali written in Paschimbanga, the same tokenizers were run on two more sets:

- **Tagore**: all 33 stories of Rabindranath Tagore's *Golpoguccho*, volume 1 (কাবুলিওয়ালা, পোস্ট্‌মাস্টার, ছুটি, সুভা, সমাপ্তি and the rest; 70,137 words), from Bengali Wikisource. Literary *sadhu bhasha* of the 1890s.
- **Paschimbanga Wikipedia**: 209 Bengali Wikipedia articles whose opening mentions কলকাতা or পশ্চিমবঙ্গ (99,183 words; selected by `scripts/prepare_bnwiki.py`). Modern written *cholito bhasha*.

Tokens per 100 Bengali words:

| Tokenizer | FLORES (translated news) | Tagore (1890s *sadhu*) | Paschimbanga Wikipedia (modern *cholito*) | Clusters cut: FLORES / Tagore / modern |
|---|---:|---:|---:|---:|
| IndicBERT v2 (IIT Madras) | 143 | 171 | 153 | 3.4% / 6.3% / 4.1% |
| Gemma 3 (Google) ¹ | 171 | 176 | 182 | 6.6% / 8.4% / 7.4% |
| BLOOM (BigScience) | 168 | 179 | 176 | 9.8% / 12.2% / 10.1% |
| NLLB-200 (Meta) | 204 | 228 | 234 | 11.3% / 13.2% / 14.3% |
| Sarvam-1 (Sarvam, India) | 210 | 231 | 211 | 10.9% / 16.1% / 12.1% |
| XLM-RoBERTa (Meta) | 219 | 249 | 237 | 10.1% / 12.3% / 11.8% |
| gpt-oss / GPT-4o (OpenAI, o200k) | 237 | 257 | 261 | 22.8% / 28.8% / 25.8% |
| DeepSeek-V3 | 284 | 287 | 308 | 31.7% / 35.0% / 34.9% |
| Mistral Nemo (Tekken) | 297 | 306 | 303 | 32.5% / 38.8% / 33.1% |
| Mistral Small 3.1, Hugging Face file ² | 414 | 396 | 424 | 59.5% / 59.3% / 59.2% |
| Qwen 2.5 / Qwen 3 (Alibaba) | 722 | 689 | 746 | 59.5% / 59.3% / 59.3% |
| Llama 3.1 (Meta) ¹ | 814 | 786 | 846 | 70.9% / 71.5% / 70.6% |
| Phi-4 (Microsoft) / GPT-4 (OpenAI, cl100k) | 820 | 793 | 853 | 71.0% / 71.5% / 70.6% |

**The tax is the same in all three.** For every tokenizer, Tagore costs 0.95–1.19 times its FLORES figure and modern Paschimbanga Bengali 1.01–1.15 times, and the order from best to worst barely moves. On Llama 3.1, GPT-4's cl100k and Phi-4, one Bengali word costs about **8 tokens** in all three sets; an English word in FLORES costs about 1.2 on the same tokenizers. (Words are not one-to-one between languages, so this per-word figure is a picture of the cost; the tax itself is the sentence-for-sentence table in phase 1.)

Tokenizers trained on plenty of modern Bengali (IndicBERT v2, NLLB-200, XLM-RoBERTa, Sarvam-1) find Tagore's *sadhu bhasha* 10–19% harder than FLORES; the tokenizers that already cut Bengali into small pieces cost about the same on every set.

Run `python scripts/fetch_tagore.py`, `python scripts/prepare_bnwiki.py` and `python scripts/measure_bengali.py`; numbers in [`results/bengali_sets.json`](results/bengali_sets.json).

## Phase 2b: what the tax costs on a GPU

First results, from a Google Colab GPU run of [the notebook](notebooks/amar_bhasha_gpu_cost.ipynb): the same 200 FLORES sentences in English and Bengali (50 written token by token), on three small open models whose tokenizers are exactly those measured above. Bengali ÷ English, same text:

| Model (tokenizer) | Tokens | **Time to write** | **GPU memory** (one long passage) |
|---|---:|---:|---:|
| Llama 3.2 1B (Llama 3.1 tokenizer) | 5.81× | **5.86×** | **5.90×** |
| Qwen 2.5 1.5B | 5.07× | **5.02×** | **5.14×** |
| Gemma 3 1B | 1.23× | 1.28× | 1.26× |

**The token tax is a real cost on a GPU.** Writing a Bengali sentence takes about six times as long as writing the same sentence in English on Llama, and five times on Qwen; reading a long Bengali passage takes about six times the memory. Time and memory follow the token count almost exactly. Gemma, whose tokenizer treats Bengali fairly, stays within 1.3× of English on every measure: the cost comes from the tokenizer, not from the language.

*Not used as a finding:* the time to read one short sentence (0.6×, 1.45× and 1.0×). A GPU processes a short sentence's tokens in parallel, so this time is mostly fixed overhead; and the first version of the notebook measured all English sentences before all Bengali ones, so start-up cost fell unevenly. The notebook now measures the two languages in turn and also times reading one long passage. Raw numbers: [`results/gpu_colab_run1.json`](results/gpu_colab_run1.json).

[**Run it yourself in Google Colab**](https://colab.research.google.com/github/Shakhtar-Sankur/amar-bhasha/blob/main/notebooks/amar_bhasha_gpu_cost.ipynb) (Runtime → T4 GPU → Run all, about 10–15 minutes).

## Phase 3: how much can a tokenizer fix remove?

`scripts/extend_vocab.py` learns Bengali pieces from Bengali Wikipedia (39.9 million words, **excluding every test article**), adds the first 4,000–32,000 of them to Llama 3.1's and Qwen's tokenizers after all of their own merges, and adds combining marks (`\p{M}`) to the word pattern. Then it counts again:

| Tokenizer | Bengali pieces added | Bengali tax (FLORES) | Tagore tokens | Paschimbanga Wikipedia tokens | English | Hindi | Tamil |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 3.1 | none | 5.76× | – | – | – | – | – |
| Llama 3.1 | 4,000 | 1.70× | −67% | −73% | unchanged | +2.4% | unchanged |
| Llama 3.1 | 8,000 | 1.49× | −70% | −76% | unchanged | +2.4% | unchanged |
| Llama 3.1 | 16,000 | 1.33× | −73% | −79% | unchanged | +2.4% | unchanged |
| Llama 3.1 | **32,000** | **1.22×** | **−76%** | **−81%** | unchanged | +2.4% | unchanged |
| Qwen 2.5 / 3 | none | 5.03× | – | – | – | – | – |
| Qwen 2.5 / 3 | 4,000 | 1.99× | −57% | −60% | unchanged | 0.0% | unchanged |
| Qwen 2.5 / 3 | 32,000 | 1.64× | −66% | −67% | unchanged | −0.6% | unchanged |

**What it means:** adding 32,000 Bengali pieces to Llama 3.1's 128,000 (a 25% larger vocabulary) brings its Bengali tax from 5.76× down to **1.22×**, level with Gemma 3, and cuts Tagore's stories to a quarter of the tokens. Even 4,000 pieces remove most of the tax. English is untouched (identical token for token), every text decodes back exactly (0 errors on all six sets), and every special token keeps its id. The word-pattern change costs Llama 2.4% more tokens on Hindi, because Llama's own merges were learned with the old pattern.

**What it does not mean:** this changes only the tokenizer. A model cannot use new pieces until it is trained further, so that their embeddings are learned (continued pre-training on Bengali text). Phase 3 measures how much of the tax a tokenizer fix can remove; it does not retrain a model. Numbers in [`results/vocab_extension.json`](results/vocab_extension.json).

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./fetch.sh                             # FLORES-200, Bengali Wikipedia and the public tokenizer files (not stored here)
python scripts/measure.py              # phase 1: the token-tax table
python scripts/mistral_check.py        # official vs Hugging Face Mistral tokenizers
python scripts/mistral_pr84_check.py   # the fix proposed in Mistral Small 3.1's pull request #84
python scripts/fetch_tagore.py         # Golpoguccho, volume 1, from Bengali Wikisource (slow: the site limits request rates)
python scripts/prepare_bnwiki.py       # Paschimbanga test set and learning text from Bengali Wikipedia
python scripts/measure_bengali.py      # phase 2: FLORES, Tagore and modern Bengali
python scripts/extend_vocab.py         # phase 3: Bengali vocabulary extension
```

Measured on 10 December 2026 with `tokenizers` 0.23.3, `tiktoken` 0.14.0, `mistral-common` 1.13.1, `transformers` 5.27.0 and `pyarrow` 26.0.1.

## Limits

- The GPU results come from one Colab run on small (1–1.5 billion parameter) models; the short-sentence reading time from that run is not reliable (see phase 2b). Larger models and repeated runs are still to be measured.
- FLORES-200 is a professional translation of English news-style text. Tagore is native Bengali in 1890s *sadhu bhasha*. The Paschimbanga Wikipedia set is modern *written* Bengali; truly spoken Bengali (conversation, film dialogue) has not been tested, for want of a freely licensed source.
- The cluster-cut figure is computed from the character offsets each tokenizer reports, and is not available for the tiktoken rows.
- Phase 3 changes tokenizers only; no model was retrained.

## Prior work

Petrov, La Malfa, Torr and Bibi showed in 2023 that tokenizers treat languages unequally (*Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023), also using FLORES-200. Amar Bhasha focuses on Bengali, covers the 2025–26 generation of models, measures broken letter-clusters, traces the cause to the word-splitting pattern, checks native and modern Bengali from Paschimbanga, and measures how much a vocabulary extension removes.

## Next

1. Re-run the improved notebook for reliable reading times, and add larger models.
2. Continued pre-training of a small model with the extended tokenizer, to measure the gain in practice.
3. Report the findings to model and tool maintainers.

## Licence

Code: MIT, see [LICENSE](LICENSE). FLORES-200 (CC BY-SA 4.0) and Bengali Wikipedia (CC BY-SA 4.0) are downloaded by the scripts, not redistributed here. Rabindranath Tagore's works are in the public domain in India; the Wikisource transcriptions are downloaded by `scripts/fetch_tagore.py`, not redistributed here. Tokenizer files belong to their publishers.

---

Sankur Kundu · Kolkata, Paschimbanga
