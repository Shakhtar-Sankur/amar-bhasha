"""Amar Bhasha - three kinds of Bengali: FLORES-200 (translated news), Tagore's Golpoguccho vol. 1
(1890s literary sadhu bhasha) and Bengali Wikipedia articles about Kolkata and Paschimbanga (modern
written cholito bhasha). Reports tokens per 100 Bengali words and the share of letter-clusters cut, for
each tokenizer. Run from the repository root after ./fetch.sh, scripts/fetch_tagore.py and
scripts/prepare_bnwiki.py."""
import glob, json, os, sys, regex
from tokenizers import Tokenizer
import tiktoken
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import MODELS, split_stats
BENG = regex.compile(r"[ঀ-৿]")
def words(text): return sum(1 for w in text.split() if BENG.search(w))
tagore = [l.rstrip("\n") for f in sorted(glob.glob("data/tagore/*.txt")) for l in open(f, encoding="utf-8") if l.strip()]
flores = [l.rstrip("\n") for l in open("data/flores200_dataset/devtest/ben_Beng.devtest", encoding="utf-8")]
modern = [l.rstrip("\n") for l in open("data/modern/paschimbanga_test.txt", encoding="utf-8") if l.strip()]
corpora = {"FLORES": flores, "Tagore": tagore, "Modern": modern}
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
for r in rows:
    r["Tagore_vs_FLORES"] = round(r["Tagore_per100w"] / r["FLORES_per100w"], 2)
    r["Modern_vs_FLORES"] = round(r["Modern_per100w"] / r["FLORES_per100w"], 2)
json.dump({"words": nwords, "stories": len(glob.glob("data/tagore/*.txt")), "rows": rows}, open("results/bengali_sets.json", "w"), ensure_ascii=False, indent=1)
print("words:", nwords)
print(f"{'model':34}{'FLORES':>8}{'Tagore':>8}{'Modern':>8}{'M/F':>6}{'F cut%':>8}{'T cut%':>8}{'M cut%':>8}")
for r in sorted(rows, key=lambda r: r["Tagore_per100w"]):
    print(f"{r['model']:34}{r['FLORES_per100w']:>8}{r['Tagore_per100w']:>8}{r['Modern_per100w']:>8}{r['Modern_vs_FLORES']:>6}{str(r.get('FLORES_split_pct','-')):>8}{str(r.get('Tagore_split_pct','-')):>8}{str(r.get('Modern_split_pct','-')):>8}")
