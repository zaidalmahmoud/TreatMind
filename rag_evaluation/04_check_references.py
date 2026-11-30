"""Step 4: check whether the references the model reported exist.

PMIDs are checked in PubMed (NCBI E-utilities esummary) and DOIs in Crossref. Both are free and need
no key. A reference whose PMID or DOI does not exist is counted as fabricated. Titles are kept for
spot-checking.
Output: outputs/reference_check.csv  (kind, id, exists, title)
"""
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from common import OUT, digits, read_jsonl

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>|]+", re.I)


def clean_doi(d):
    m = DOI_RE.search(str(d or ""))
    if not m:
        return ""
    doi = re.split(r"/(?:attachment|suppl|full|abstract|pdf)\b", m.group(0), flags=re.I)[0]  # drop URL paths after the DOI
    return doi.rstrip(".,;)").lower()


pmids, dois = set(), set()
for a in read_jsonl(OUT / "answers.jsonl"):
    for it in ((a.get("parsed") or {}).get("items") or []):
        if not isinstance(it, dict):
            continue
        if digits(it.get("pmid")):
            pmids.add(digits(it.get("pmid")))
        for f in ("doi", "reference", "safety_reference"):
            d = clean_doi(it.get(f))
            if d:
                dois.add(d)
print(len(pmids), "PMIDs and", len(dois), "DOIs to check")

rows = []
pm = sorted(pmids)
for i in range(0, len(pm), 100):
    batch = pm[i:i + 100]
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id="
           + ",".join(batch))
    with urllib.request.urlopen(url, timeout=60) as r:
        res = json.load(r).get("result", {})
    for p in batch:
        rec = res.get(p, {})
        ok = bool(rec) and "error" not in rec and bool(rec.get("title"))
        rows.append({"kind": "pmid", "id": p, "exists": int(ok), "title": rec.get("title", "")})
    time.sleep(0.5)

for n, d in enumerate(sorted(dois), 1):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(d) + "?mailto=treatmind@example.org"
    exists, title = 0, ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                msg = json.load(r)["message"]
                exists, title = 1, (msg.get("title") or [""])[0]
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            time.sleep(2 ** attempt)
        except Exception:  # noqa: BLE001
            time.sleep(2 ** attempt)
    else:
        exists = -1  # could not be checked (network); excluded from the rate
    rows.append({"kind": "doi", "id": d, "exists": exists, "title": title})
    if n % 25 == 0:
        print(f"  {n}/{len(dois)} DOIs checked")
    time.sleep(0.2)

with open(OUT / "reference_check.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["kind", "id", "exists", "title"])
    w.writeheader()
    w.writerows(rows)
print("not found:", sum(r["exists"] == 0 for r in rows), "| unchecked:", sum(r["exists"] == -1 for r in rows))
