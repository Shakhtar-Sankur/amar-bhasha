"""Amar Bhasha - native Bengali check: Tagore's Golpoguccho (volume 1, 33 stories) against the
translated FLORES-200 Bengali. Reports tokens per 100 Bengali words and the share of letter-clusters
cut, for each tokenizer. Run from the repository root after ./fetch.sh and scripts/fetch_tagore.py."""
import glob, json, os, sys, regex
from tokenizers import Tokenizer
import tiktoken
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import MODELS, split_stats
BENG = regex.compile(r"[ঀ-৿]")
def words(text): return sum(1 for w in text.split() if BENG.search(w))
tagore = [l.rstrip("\n") for f in sorted(glob.glob("data/tagore/*.txt")) for l in open(f, encoding="utf-8") if l.strip()]
flores = [l.rstrip("\n") for l in open("data/flores200_dataset/devtest/ben_Beng.devtest", encoding="utf-8")]
corpora = {"Tagore": tagore, "FLORES": flores}
nwords = {k: sum(words(t) for t in v) for k, v in corpora.items()}
rows = []
for label, f, note in MODELS:
    tk = Tokenizer.from_file(f"tok/{f}.json"); row = {"model": label}
    for name, lines in corpora.items():
        n = cl = sp = 0
        for t in lines:
            e = tk.encode(t, add_special_tokens=False); n += len(e.ids)
            c, s, _ = split_stats(e, t); cl += c; sp += s
        row[name + "_per100w"] = round(100 * n / nwords[name], 1); row[name + "_split_pct"] = round(100 * sp / cl, 1)
    rows.append(row); print(label, row, file=sys.stderr)
for label, enc in [("GPT-4 / GPT-3.5 (OpenAI, cl100k)", "cl100k_base"), ("GPT-4o (OpenAI, o200k)", "o200k_base")]:
    e = tiktoken.get_encoding(enc); row = {"model": label}
    for name, lines in corpora.items(): row[name + "_per100w"] = round(100 * sum(len(e.encode(t)) for t in lines) / nwords[name], 1)
    rows.append(row)
for r in rows: r["Tagore_vs_FLORES"] = round(r["Tagore_per100w"] / r["FLORES_per100w"], 2)
json.dump({"words": nwords, "stories": len(glob.glob("data/tagore/*.txt")), "rows": rows}, open("results/tagore.json", "w"), ensure_ascii=False, indent=1)
print("words:", nwords)
print(f"{'model':34}{'Tagore/100w':>12}{'FLORES/100w':>12}{'ratio':>7}{'T split%':>9}{'F split%':>9}")
for r in sorted(rows, key=lambda r: r["Tagore_per100w"]):
    print(f"{r['model']:34}{r['Tagore_per100w']:>12}{r['FLORES_per100w']:>12}{r['Tagore_vs_FLORES']:>7}{str(r.get('Tagore_split_pct','-')):>9}{str(r.get('FLORES_split_pct','-')):>9}")
