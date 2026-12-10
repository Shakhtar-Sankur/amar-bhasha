"""Amar Bhasha - Phase 1: the Bengali token tax.
Counts tokens for the same 1012 FLORES-200 devtest sentences in English and Bengali
(with Hindi and Tamil for reference), for the tokenizers of widely used open models."""
import json, os, sys, regex
from tokenizers import Tokenizer
import tiktoken
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
LANGS = {"English": "eng_Latn", "Bengali": "ben_Beng", "Hindi": "hin_Deva", "Tamil": "tam_Taml"}
TEXT = {k: [l.rstrip("\n") for l in open(f"{P}/data/flores200_dataset/devtest/{v}.devtest", encoding="utf-8")] for k, v in LANGS.items()}
MODELS = [  # (label, file, note)
 ("Llama 3.1 (Meta)", "unsloth_Llama-3.1-8B-Instruct", "tokenizer copied by Unsloth"),
 ("Gemma 3 (Google)", "unsloth_gemma-3-4b-it", "tokenizer copied by Unsloth"),
 ("Qwen 2.5 (Alibaba)", "Qwen_Qwen2.5-7B-Instruct", ""),
 ("Qwen 3 (Alibaba)", "Qwen_Qwen3-8B", ""),
 ("DeepSeek-V3", "deepseek-ai_DeepSeek-V3", ""),
 ("Phi-4 (Microsoft)", "microsoft_phi-4", ""),
 ("gpt-oss (OpenAI)", "openai_gpt-oss-20b", ""),
 ("Mistral Nemo", "mistralai_Mistral-Nemo-Instruct-2407", ""),
 ("Mistral Small 3.1", "unsloth_Mistral-Small-3.1-24B-Instruct-2503", "tokenizer copied by Unsloth"),
 ("BLOOM (BigScience)", "bigscience_bloom", ""),
 ("NLLB-200 (Meta)", "facebook_nllb-200-distilled-600M", ""),
 ("XLM-RoBERTa (Meta)", "FacebookAI_xlm-roberta-base", ""),
 ("Sarvam-1 (India)", "sarvamai_sarvam-1", ""),
 ("IndicBERT v2 (IIT Madras)", "ai4bharat_IndicBERTv2-MLM-only", ""),
]
def split_stats(enc, text):
    """akshara (grapheme cluster) split count and byte-split character count."""
    bounds = set()
    for (a, b) in enc.offsets:
        if b > a: bounds.add(a); bounds.add(b)
    # characters covered by more than one token with the identical one-char span = split into bytes
    span_count = {}
    for (a, b) in enc.offsets:
        if b - a == 1: span_count[a] = span_count.get(a, 0) + 1
    byte_split = sum(1 for c in span_count.values() if c > 1)
    clusters = split = 0; pos = 0
    for g in regex.findall(r"\X", text):
        a, b = pos, pos + len(g); pos = b
        if g.isspace() or len(g) == 1 and not g.isalpha(): continue
        clusters += 1
        if any(a < p < b for p in bounds) or any(span_count.get(c, 0) > 1 for c in range(a, b)): split += 1
    return clusters, split, byte_split
def main():
    res = []
    for label, f, note in MODELS:
        tk = Tokenizer.from_file(f"{P}/tok/{f}.json")
        row = {"model": label, "note": note, "vocab": tk.get_vocab_size()}
        for lang, lines in TEXT.items():
            n = cl = sp = bs = 0
            for t in lines:
                e = tk.encode(t, add_special_tokens=False); n += len(e.ids)
                if lang != "English":
                    c, s, b = split_stats(e, t); cl += c; sp += s; bs += b
            row[lang] = n
            if lang != "English": row[lang + "_akshara_split_pct"] = round(100 * sp / cl, 1)
        res.append(row); print(label, {k: row[k] for k in LANGS}, file=sys.stderr)
    for name, encname in [("GPT-4 / GPT-3.5 (OpenAI, cl100k)", "cl100k_base"), ("GPT-4o (OpenAI, o200k)", "o200k_base")]:
        enc = tiktoken.get_encoding(encname)
        row = {"model": name, "note": "tiktoken; split rate not measured", "vocab": enc.n_vocab}
        for lang, lines in TEXT.items(): row[lang] = sum(len(enc.encode(t)) for t in lines)
        res.append(row)
    chars = {lang: sum(len(t) for t in lines) for lang, lines in TEXT.items()}
    for r in res:
        for lang in LANGS:
            if lang != "English": r[lang + "_tax"] = round(r[lang] / r["English"], 2)
    json.dump({"chars": chars, "rows": res}, open(f"{P}/results/token_tax.json", "w"), ensure_ascii=False, indent=1)
    print(f"{'model':34}{'vocab':>8}{'Eng':>8}{'Ben':>8}{'tax':>6}{'split%':>8}{'Hindi':>6}{'Tamil':>6}")
    for r in sorted(res, key=lambda r: r["Bengali_tax"]):
        print(f"{r['model']:34}{r['vocab']:>8}{r['English']:>8}{r['Bengali']:>8}{r['Bengali_tax']:>6}{str(r.get('Bengali_akshara_split_pct','-')):>8}{r['Hindi_tax']:>6}{r['Tamil_tax']:>6}")

if __name__ == "__main__":
    main()
