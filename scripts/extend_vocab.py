"""Amar Bhasha - phase 3: how much of the Bengali token tax can a tokenizer fix remove?

1. Learn Bengali pieces (byte-level BPE merges) from Bengali Wikipedia text that excludes every
   test article (data/bnwiki_train.txt from scripts/prepare_bnwiki.py).
2. Add the first N of them to an existing tokenizer (Llama 3.1, Qwen 2.5/3), after all of its own
   merges, and add combining marks (\\p{M}) to its word pattern so vowel signs stay inside words.
3. Count tokens again on FLORES-200 (English, Bengali, Hindi, Tamil), Tagore's Golpoguccho and the
   modern Paschimbanga Wikipedia set, and check that every text decodes back exactly.

This changes only the tokenizer. A model needs further training before it can use the new pieces.
Run from the repository root after ./fetch.sh, scripts/fetch_tagore.py and scripts/prepare_bnwiki.py."""
import glob, json, os, sys, unicodedata
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, trainers
NEW = [4000, 8000, 16000, 32000]
TARGETS = {"Llama 3.1 (Meta)": "unsloth_Llama-3.1-8B-Instruct", "Qwen 2.5 / Qwen 3 (Alibaba)": "Qwen_Qwen2.5-7B-Instruct"}
def fix_pattern(pre):
    s = json.dumps(pre)
    if "p{M}" in s: return pre
    # a word is a run of letters OR marks; marks are not punctuation
    s = s.replace("\\\\p{L}+", "[\\\\p{L}\\\\p{M}]+").replace("\\\\p{L}\\\\p{N}]", "\\\\p{L}\\\\p{M}\\\\p{N}]")
    return json.loads(s)
def split_regex(pre):
    return next(p["pattern"]["Regex"] for p in pre["pretokenizers"] if p["type"] == "Split")
def learn(pattern, n, every=4):
    lines = (l for i, l in enumerate(open("data/bnwiki_train.txt", encoding="utf-8")) if i % every == 0)
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tr = trainers.BpeTrainer(vocab_size=256 + n, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    bpe.train_from_iterator(lines, tr)
    return [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1)) for m in json.loads(bpe.to_str())["model"]["merges"]]
def extend(base, merges, n):
    j = json.loads(json.dumps(base)); m = j["model"]; vocab = m["vocab"]
    as_list = isinstance(m["merges"][0], list)
    # Keep every special token on its original id: list them in the vocabulary too, otherwise the
    # tokenizers library renumbers them after the vocabulary grows and new pieces collide with them.
    for a in j["added_tokens"]: vocab.setdefault(a["content"], a["id"])
    nid = max(vocab.values()) + 1; added = 0
    have = set(map(tuple, m["merges"])) if as_list else set(tuple(x.split(" ", 1)) for x in m["merges"])
    for a, b in merges[:n]:
        if a not in vocab or b not in vocab or (a, b) in have: continue
        m["merges"].append([a, b] if as_list else f"{a} {b}"); have.add((a, b))
        if a + b not in vocab: vocab[a + b] = nid; nid += 1; added += 1
    j["pre_tokenizer"] = fix_pattern(j["pre_tokenizer"])
    tk = Tokenizer.from_str(json.dumps(j))
    for a in base["added_tokens"]:
        assert tk.token_to_id(a["content"]) == a["id"], f"special token moved: {a['content']}"
    return tk, added
def load_sets():
    fl = {l: [x.rstrip("\n") for x in open(f"data/flores200_dataset/devtest/{c}.devtest", encoding="utf-8")]
          for l, c in [("English", "eng_Latn"), ("Bengali", "ben_Beng"), ("Hindi", "hin_Deva"), ("Tamil", "tam_Taml")]}
    fl["Tagore"] = [l.rstrip("\n") for f in sorted(glob.glob("data/tagore/*.txt")) for l in open(f, encoding="utf-8") if l.strip()]
    fl["Modern"] = [l.rstrip("\n") for l in open("data/modern/paschimbanga_test.txt", encoding="utf-8") if l.strip()]
    return fl
def count(tk, lines, check=False, nfc=False):
    """Token count; with check, also the number of texts that do not decode back to the input
    (to its NFC form for tokenizers, such as Qwen's, that normalise text to NFC by design)."""
    n = 0; bad = 0
    for t in lines:
        ids = tk.encode(t, add_special_tokens=False).ids; n += len(ids)
        if check and tk.decode(ids) != (unicodedata.normalize("NFC", t) if nfc else t): bad += 1
    return n, bad
def main():
    sets = load_sets(); out = {}
    for label, f in TARGETS.items():
        base_json = json.load(open(f"tok/{f}.json"))
        base = Tokenizer.from_str(json.dumps(base_json))
        merges = learn(split_regex(fix_pattern(base_json["pre_tokenizer"])), max(NEW))
        b = {k: count(base, v)[0] for k, v in sets.items()}
        rows = [{"new_pieces": 0, "added_vocab": 0, **b}]
        for n in NEW:
            tk, added = extend(base_json, merges, n)
            r = {"new_pieces": n, "added_vocab": added}
            for k, v in sets.items():
                c, bad = count(tk, v, check=True, nfc=(base_json.get("normalizer") or {}).get("type") == "NFC")
                r[k] = c; r[k + "_decode_errors"] = bad
            rows.append(r)
            print(label, n, {k: r[k] for k in sets}, "decode errors", sum(r[k + "_decode_errors"] for k in sets), file=sys.stderr)
        for r in rows: r["Bengali_tax"] = round(r["Bengali"] / r["English"], 2)
        out[label] = rows
    json.dump(out, open("results/vocab_extension.json", "w"), ensure_ascii=False, indent=1)
    for label, rows in out.items():
        print(label)
        print(f"  {'new':>6}{'English':>9}{'Bengali':>9}{'tax':>6}{'Tagore':>9}{'Modern':>9}{'Hindi':>9}{'Tamil':>9}{'errors':>8}")
        for r in rows:
            e = sum(v for k, v in r.items() if k.endswith("_decode_errors"))
            print(f"  {r['new_pieces']:>6}{r['English']:>9}{r['Bengali']:>9}{r['Bengali_tax']:>6}{r['Tagore']:>9}{r['Modern']:>9}{r['Hindi']:>9}{r['Tamil']:>9}{e:>8}")
if __name__ == "__main__": main()
