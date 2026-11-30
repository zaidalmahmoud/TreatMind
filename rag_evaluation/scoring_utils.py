"""Matching helpers shared by 05_score.py and 07_showcase.py."""
import re
import unicodedata

from common import norm


def fold(s):
    """Lower-case and strip accents (Sánchez -> sanchez) so reference matching is not spelling-sensitive."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s or "")) if not unicodedata.combining(c)).lower()

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>|]+", re.I)



def close(a, b, tol=0.0051):
    try:
        return a is not None and b is not None and abs(float(a) - float(b)) < tol
    except (TypeError, ValueError):
        return False


def clean_doi(d):
    m = DOI_RE.search(str(d or ""))
    if not m:
        return ""
    doi = re.split(r"/(?:attachment|suppl|full|abstract|pdf)\b", m.group(0), flags=re.I)[0]  # drop URL paths after the DOI
    return doi.rstrip(".,;)").lower()


def title_matches(title, reference_text, threshold=0.5):
    """True if most content words of the PubMed/Crossref title appear in the reference the model wrote.
    Used to catch identifiers that exist but belong to a different paper."""
    words = [w for w in re.findall(r"[a-z0-9]+", fold(title)) if len(w) >= 4]
    if not words:
        return True
    ref = fold(reference_text)
    return sum(w in ref for w in words) / len(words) >= threshold


def item_dois(it):
    return {d for d in (clean_doi(it.get(f)) for f in ("doi", "reference", "safety_reference")) if d}


def locator_keys(text):
    t = str(text or "").lower().replace("figure", "fig").replace("supplementary", "appendix")
    keys = {f"{k.rstrip('.')}:{v}" for k, v in
            re.findall(r"\b(table|fig\.?|analysis|appendix|supplement)\s*([a-z]?\d+(?:\.\d+)*[a-z]?)", t)}
    keys |= {f"p:{p}" for p in re.findall(r"\bpp?\.\s*(\d+)", t)}
    keys |= {f"appendix:{a}" for a in re.findall(r"\bappendix\s+([a-z])\b", t)}
    keys = {k.replace("fig.:", "fig:") for k in keys}
    if not keys:  # locators given only as a section (e.g. "Results", "Abstract", "Table (summary ...)")
        keys = {f"sec:{w}" for w in re.findall(r"\b(results|abstract|methods|discussion|summary)\b", t)}
    return keys


def locator_match(gold_text, pred_text):
    """True if the answer's locator shares a table/figure/page/appendix key with the gold locator.
    When the gold locator names only a section (e.g. "Results"), the answer is matched on that section."""
    gk = locator_keys(gold_text)
    if not gk:
        return None
    pk = locator_keys(pred_text)
    if all(k.startswith("sec:") for k in gk):
        t = str(pred_text or "").lower()
        pk |= {f"sec:{w}" for w in re.findall(r"\b(results|abstract|methods|discussion|summary)\b", t)}
    return bool(gk & pk)


def safety_ref_keys(src):
    keys = []
    for part in str(src or "").split(" | "):
        part = re.sub(r"^[A-Z][^,(]{0,60}:\s+", "", part.strip())  # drop labels such as "Exposure Therapy: "
        for d in DOI_RE.findall(part):
            keys.append(("doi", d.rstrip(".,;)").lower()))
        for n in re.findall(r"#\s?(\d{6})", part):
            keys.append(("num", n))
        for k in re.findall(r"\b(K\d{6}|DEN\d{6})\b", part):
            keys.append(("num", k.lower()))
        for c in re.findall(r"\b((?:CG|NG|QS|TA)\d{2,3})\b", part):
            keys.append(("code", c.lower()))
        for u in re.findall(r"https?://([^\s|]+)", part):
            keys.append(("url", u.lower().rstrip("/.").split("?")[0]))
        if "food and drug administration" not in part.lower():
            au = fold(part.split(",")[0].split("(")[0].strip())
            yr = re.search(r"\((\d{4}|n\.d\.)", part)
            if au and yr:
                keys.append(("auyr", (au, yr.group(1))))
    return keys


def ref_matches(keys, pred_text):
    p = fold(pred_text)
    pd_digits = set(re.findall(r"\d+", p))
    for kind, k in keys:
        if kind == "doi" and k in p:
            return True
        if kind == "num" and (k in pd_digits or k in p):
            return True
        if kind in ("code", "url") and k in p:
            return True
        if kind == "auyr" and k[0] in p and k[1] in p:
            return True
    return False


def term_grounded(term, text_norm, text_tokens):
    t = norm(term)
    if not t:
        return True
    if t in text_norm:
        return True
    toks = [w for w in t.split() if len(w) >= 4]
    return bool(toks) and all(w in text_tokens for w in toks)


