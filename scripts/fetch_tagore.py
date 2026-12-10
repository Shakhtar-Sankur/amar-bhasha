"""Download Rabindranath Tagore's Golpoguccho, volume 1 (all 33 stories), from Bengali Wikisource
as plain text into data/tagore/. Tagore's works are in the public domain; the text is not stored in
this repository. Run from the repository root."""
import json, os, re, time, urllib.error, urllib.parse, urllib.request
from html.parser import HTMLParser
API = "https://bn.wikisource.org/w/api.php"
UA = {"User-Agent": "amar-bhasha/1.0"}
BOOK = "গল্পগুচ্ছ (প্রথম খণ্ড)/"
def get(params):
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    for i in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers=UA), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:  # respect the server's rate limit
            time.sleep(int(e.headers.get("Retry-After", 10)) + 2 if e.code == 429 else 5 * (i + 1))
        except OSError:
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"failed: {params}")
class Text(HTMLParser):
    SKIP = ("ws-noexport", "mw-references", "reference", "pagenum", "mw-editsection", "noprint", "headertemplate", "footertemplate", "wikisource-header-template")
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
    def __init__(self): super().__init__(); self.out = []; self.depth = 0; self.stack = []
    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "") or ""
        skip = tag in ("style", "script", "sup", "figure", "audio") or any(s in cls for s in self.SKIP)
        if tag not in self.VOID:
            self.stack.append(skip); self.depth += skip
        if tag in ("p", "br", "div", "li") and not self.depth: self.out.append("\n")
    def handle_endtag(self, tag):
        if tag in self.VOID: return
        if self.stack: self.depth -= self.stack.pop()
    def handle_data(self, d):
        if not self.depth: self.out.append(d)
def to_text(html):
    p = Text(); p.feed(html)
    txt = re.sub(r"[ \t\u00a0]+", " ", "".join(p.out))
    return "\n".join(l.strip() for l in txt.splitlines() if re.search(r"[\u0980-\u09FF]", l)) + "\n"
def main():
    os.makedirs("data/tagore_html", exist_ok=True); os.makedirs("data/tagore", exist_ok=True)
    titles = [p["title"] for p in get({"action": "query", "list": "allpages", "apprefix": BOOK, "aplimit": 100})["query"]["allpages"]]
    for t in titles:
        raw = f"data/tagore_html/{t.split('/')[-1]}.html"
        if not os.path.exists(raw):
            open(raw, "w", encoding="utf-8").write(get({"action": "parse", "page": t, "prop": "text"})["parse"]["text"])
            time.sleep(10)
    for raw in sorted(os.listdir("data/tagore_html")):
        open(f"data/tagore/{raw[:-5]}.txt", "w", encoding="utf-8").write(to_text(open(f"data/tagore_html/{raw}", encoding="utf-8").read()))
    print(len(titles), "stories in data/tagore/")
if __name__ == "__main__": main()
