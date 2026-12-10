"""Split Bengali Wikipedia (wikimedia/wikipedia, 20231101.bn, CC BY-SA 4.0) into
  data/modern/paschimbanga_test.txt  - articles whose opening (first 400 characters) mentions
                                       কলকাতা or পশ্চিমবঙ্গ: modern written Bengali about Paschimbanga
  data/bnwiki_train.txt              - every other article, used only to learn Bengali pieces (phase 3)
No article appears in both. Run from the repository root after ./fetch.sh."""
import glob, os, re, random
import pyarrow.parquet as pq
BENG = re.compile(r"[ঀ-৿]")
KEY = ("কলকাতা", "পশ্চিমবঙ্গ")
def paras(text):
    for p in text.split("\n"):
        p = p.strip()
        if len(p) >= 80 and len(BENG.findall(p)) > 0.6 * len(p.replace(" ", "")): yield p
os.makedirs("data/modern", exist_ok=True)
test, train, ntest = [], [], 0
for f in sorted(glob.glob("data/bnwiki/*.parquet")):
    t = pq.read_table(f, columns=["id", "title", "text"]).to_pydict()
    for i, title, text in zip(t["id"], t["title"], t["text"]):
        ps = list(paras(text))
        words = sum(len(p.split()) for p in ps)
        if any(k in text[:400] for k in KEY):
            if words >= 150: test.append((int(i), ps))
        else:
            train.extend(ps)
test.sort()
random.Random(1778).shuffle(test)          # 1778: the year of the first Bengali printed book, at Hooghly
out, w = [], 0
for i, ps in test:
    if w >= 100_000: break
    out.extend(ps); w += sum(len(p.split()) for p in ps); ntest += 1
open("data/modern/paschimbanga_test.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
open("data/bnwiki_train.txt", "w", encoding="utf-8").write("\n".join(train) + "\n")
print(f"test: {ntest} articles, {len(out)} paragraphs, {w} words | train: {len(train)} paragraphs, {sum(len(p.split()) for p in train)} words | candidates: {len(test)}")
