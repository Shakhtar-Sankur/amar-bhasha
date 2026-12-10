"""Run from the repository root after ./fetch.sh.
Compare Mistral's official tokenizer (mistral-common + tekken.json) with the Hugging Face
tokenizer.json shipped in the same model repository, sentence by sentence on FLORES-200 devtest."""
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tokenizers import Tokenizer
import mistral_common
print("mistral-common", mistral_common.__version__)
L = {l: [x.rstrip("\n") for x in open(f"data/flores200_dataset/devtest/{c}.devtest", encoding="utf-8")] for l, c in
     [("English","eng_Latn"),("Bengali","ben_Beng"),("Hindi","hin_Deva"),("Tamil","tam_Taml"),("Thai","tha_Thai")]}
for m in ["Mistral-Small-24B-Instruct-2501", "Mistral-Small-3.1-24B-Instruct-2503", "Ministral-8B-Instruct-2410"]:
    off = Tekkenizer.from_file(f"tok/mistralai_{m}_tekken.json")
    hf = Tokenizer.from_file(f"tok/mistralai_{m}_tokenizer.json")
    nspec = off.num_special_tokens
    out = []
    for lang, lines in L.items():
        same = no = nh = 0
        for t in lines:
            a = off.encode(t, bos=False, eos=False)
            b = hf.encode(t, add_special_tokens=False).ids
            no += len(a); nh += len(b); same += (a == b)
        out.append(f"{lang}: official {no} / HF {nh} ({100*(nh-no)/no:+.1f}%), identical {same}/{len(lines)}")
    print(m); [print("   ", o) for o in out]
