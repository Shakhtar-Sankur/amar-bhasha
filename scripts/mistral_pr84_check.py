"""Does the fix proposed in Hugging Face pull request #84 for Mistral Small 3.1
(refs/pr/84 tokenizer.json) match Mistral's official tokenizer (tekken.json via mistral-common)?
Compares FLORES-200 devtest sentences and Tagore's Golpoguccho paragraphs, against both the
current main tokenizer.json and the PR's tokenizer.json. Run from the repository root after
./fetch.sh and scripts/fetch_tagore.py."""
import glob
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tokenizers import Tokenizer
M = "tok/mistralai_Mistral-Small-3.1-24B-Instruct-2503"
off = Tekkenizer.from_file(f"{M}_tekken.json")
main = Tokenizer.from_file(f"{M}_tokenizer.json")
pr = Tokenizer.from_file("tok/mistral31_pr84_tokenizer.json")
sets = {lang: [x.rstrip("\n") for x in open(f"data/flores200_dataset/devtest/{code}.devtest", encoding="utf-8")]
        for lang, code in [("English", "eng_Latn"), ("Bengali", "ben_Beng"), ("Hindi", "hin_Deva"), ("Tamil", "tam_Taml"), ("Thai", "tha_Thai")]}
sets["Bengali (Tagore)"] = [l.rstrip("\n") for f in sorted(glob.glob("data/tagore/*.txt")) for l in open(f, encoding="utf-8") if l.strip()]
for name, lines in sets.items():
    a = [off.encode(t, bos=False, eos=False) for t in lines]
    m = [main.encode(t, add_special_tokens=False).ids for t in lines]
    p = [pr.encode(t, add_special_tokens=False).ids for t in lines]
    n = sum(map(len, a))
    print(f"{name:17} official {n:7}  main {sum(map(len, m)):7} ({100 * (sum(map(len, m)) - n) / n:+.1f}%, identical {sum(x == y for x, y in zip(a, m))}/{len(lines)})"
          f"  PR#84 {sum(map(len, p)):7} (identical {sum(x == y for x, y in zip(a, p))}/{len(lines)})")
