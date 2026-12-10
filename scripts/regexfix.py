"""Run from the repository root after ./fetch.sh.
Experiment: add \\p{M} (combining marks) to the word pattern of tokenizers whose pattern lacks it,
keep the vocabulary and merges unchanged, and recount Bengali tokens."""
import json, re
from tokenizers import Tokenizer
TXT = {l: [x.rstrip("\n") for x in open(f"data/flores200_dataset/devtest/{c}.devtest", encoding="utf-8")] for l, c in [("English","eng_Latn"),("Bengali","ben_Beng")]}
def count(tk, lang): return sum(len(tk.encode(t, add_special_tokens=False).ids) for t in TXT[lang])
for f in ["unsloth_Llama-3.1-8B-Instruct", "Qwen_Qwen3-8B", "unsloth_Mistral-Small-3.1-24B-Instruct-2503", "deepseek-ai_DeepSeek-V3"]:
    j = json.load(open(f"tok/{f}.json")); s = json.dumps(j["pre_tokenizer"])
    before = {l: count(Tokenizer.from_str(json.dumps(j)), l) for l in TXT}
    s2 = s.replace("\\\\p{L}+", "[\\\\p{L}\\\\p{M}]+").replace("\\\\p{L}", "\\\\p{L}\\\\p{M}") if "\\\\p{M}" not in s else s
    j["pre_tokenizer"] = json.loads(s2)
    after = {l: count(Tokenizer.from_str(json.dumps(j)), l) for l in TXT}
    print(f"{f[:38]:40} changed={s!=s2}  Bengali {before['Bengali']} -> {after['Bengali']} ({100*(after['Bengali']-before['Bengali'])/before['Bengali']:+.1f}%)  English {before['English']} -> {after['English']}")
