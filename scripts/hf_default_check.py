"""Run from the repository root after ./fetch.sh.
What does a normal transformers user get for Mistral Small 3.1 on Bengali?"""
import transformers
from transformers import AutoTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
print("transformers", transformers.__version__)
ben = [x.rstrip("\n") for x in open("data/flores200_dataset/devtest/ben_Beng.devtest", encoding="utf-8")]
off = Tekkenizer.from_file("tok/mistralai_Mistral-Small-3.1-24B-Instruct-2503_tekken.json")
ref = [off.encode(t, bos=False, eos=False) for t in ben]
print("official tokens", sum(map(len, ref)))
for kw in [{}, {"fix_mistral_regex": True}]:
    try:
        tk = AutoTokenizer.from_pretrained("mistralai/Mistral-Small-3.1-24B-Instruct-2503", **kw)
        ids = [tk.encode(t, add_special_tokens=False) for t in ben]
        print(kw or "default", type(tk).__name__, "tokens", sum(map(len, ids)), "identical", sum(a == b for a, b in zip(ids, ref)), "/", len(ben))
    except Exception as e:
        print(kw or "default", "ERR", type(e).__name__, str(e)[:300])
