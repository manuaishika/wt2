"""Download MGSM (Shi et al., 2022) from the authors' repository into ./mgsm/.
Usage: python fetch_data.py"""
import os
import urllib.request

LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]
BASE = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm"

os.makedirs("mgsm", exist_ok=True)
for lang in LANGS:
    path = os.path.join("mgsm", f"mgsm_{lang}.tsv")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        urllib.request.urlretrieve(f"{BASE}/mgsm_{lang}.tsv", path)
    n = sum(1 for _ in open(path, encoding="utf-8"))
    assert n == 250, f"{path}: expected 250 rows, got {n}"
print("MGSM ready: 11 languages x 250 problems in ./mgsm/")
