"""Shared utilities for the TreatMind RAG evaluation.

Set TREATMIND_MOCK=1 to run the whole pipeline offline (fake embeddings and a fake
LLM). Mock mode only tests that the code runs; its numbers mean nothing.
"""
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TREATMIND_CSV", ROOT / "data" / "TreatMind_long_V2.csv"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

GEN_MODEL = os.environ.get("GEN_MODEL", "gpt-6.2-sol")
EMB_MODEL = os.environ.get("EMB_MODEL", "text-embedding-3-large")
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "low")
TOP_K = int(os.environ.get("TOP_K", "10"))
MOCK = os.environ.get("TREATMIND_MOCK") == "1"
SEED = 20261127

# Dataset-level notes are identical in every row; Note_4 (sign convention) goes in the prompt.
EXCLUDE_FROM_CHUNK = {"Note_1", "Note_2", "Note_3", "Note_4"}


# ---------------------------------------------------------------- data
def load_df():
    df = pd.read_csv(DATA, encoding="utf-8-sig", dtype=str, keep_default_na=True)
    for c in ["Effect_Size_k_Studies", "Effect_Size_n_Comparisons", "Effect_Size_N_Participants",
              "Users_Rating_N_Reviews", "Effect_Size_Source_PMID"]:
        df[c] = df[c].map(lambda v: v[:-2] if isinstance(v, str) and v.endswith(".0") else v)
    return df


def record_text(row) -> str:
    lines = [f"[Record {row['Treatment_ID']}]"]
    for col, val in row.items():
        if col in EXCLUDE_FROM_CHUNK or pd.isna(val) or str(val).strip() == "":
            continue
        lines.append(f"{col}: {val}")
    return "\n".join(lines)


def build_corpus(df):
    return [{"id": r["Treatment_ID"], "text": record_text(r)} for _, r in df.iterrows()]


# ---------------------------------------------------------------- text utils
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(s):
    return TOKEN_RE.findall(s.lower())


NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text):
    return [float(x) for x in NUM_RE.findall(text.replace("−", "-"))]


def num_supported(v, text_numbers, tol=0.0051):
    if v is None:
        return True
    try:
        v = float(v)
    except (TypeError, ValueError):
        return False
    return any(abs(v - x) < tol for x in text_numbers)


def digits(s):
    return re.sub(r"\D", "", str(s)) if s not in (None, "") else ""


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


# ---------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.avg = sum(map(len, self.toks)) / self.N
        self.tf = [Counter(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        qt = tokenize(q)
        out = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            s = 0.0
            for w in qt:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


def rrf(rankings, k=60):
    sc = Counter()
    for r in rankings:
        for pos, idx in enumerate(r):
            sc[idx] += 1.0 / (k + pos + 1)
    return [i for i, _ in sc.most_common()]


# ---------------------------------------------------------------- OpenAI
_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def _mock_embed(texts, dim=512):
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, hash(w) % dim] += 1
    return out


def embed(texts, cache_path=None):
    if cache_path and Path(cache_path).exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            return arr
    if MOCK:
        arr = _mock_embed(texts)
    else:
        vecs = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            for attempt in range(6):
                try:
                    r = client().embeddings.create(model=EMB_MODEL, input=batch)
                    vecs.extend([d.embedding for d in r.data])
                    break
                except Exception as e:  # noqa: BLE001
                    wait = 2 ** attempt
                    print(f"embedding error ({e}); retry in {wait}s")
                    time.sleep(wait)
            else:
                raise RuntimeError("embedding failed repeatedly")
        arr = np.array(vecs, dtype=np.float32)
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    if cache_path:
        np.save(cache_path, arr)
    return arr


def _mock_llm(system, user):
    """Copies values from the first record in the context. For pipeline testing only."""
    m = re.search(r"\[Record (\w+)\](.*?)(?=\[Record |\Z)", user, re.S)
    if not m:
        return json.dumps({"answerable": False, "items": [], "answer": "Not available."})
    rid, body = m.group(1), m.group(2)

    def f(col):
        mm = re.search(rf"^{col}: (.*)$", body, re.M)
        return mm.group(1).strip() if mm else None

    smd = f("Effect_Size_SMD")
    iv = f("Effect_Size_Interval")
    lo = hi = None
    if iv:
        nums = numbers_in(iv)
        if len(nums) == 2:
            lo, hi = nums
    item = {"treatment_id": rid, "treatment": f("Treatment"), "smd": float(smd) if smd else None,
            "interval_lower": lo, "interval_upper": hi, "comparator": f("Effect_Size_Control"),
            "pmid": f("Effect_Size_Source_PMID"), "fda_application_no": f("FDA_Application_No"),
            "doi": f("Effect_Size_Source_DOI"), "reference": f("Effect_Size_Source"),
            "locator": (f("Effect_Size_Provenance") or "").split(";")[0] or None,
            "conflicting_evidence": "Conflicting evidence:" in (f("Effect_Size_Note") or ""),
            "caveats": f("Effect_Size_Note"),
            "side_effects": [x.strip() for x in (f("Side_Effects") or "").split(",") if x.strip()][:6] or None,
            "warnings": f("Warnings"), "safety_reference": f("Side_Effects_Limitations_Warnings_Source"),
            "users_rating": float(f("Users_Rating")) if f("Users_Rating") else None,
            "users_rating_n_reviews": f("Users_Rating_N_Reviews")}
    return json.dumps({"answerable": True, "items": [item], "answer": "mock"})


def llm_json(system, user):
    """Returns (parsed_json_or_None, raw_text, meta)."""
    if MOCK:
        raw = _mock_llm(system, user)
        return json.loads(raw), raw, {"model": "mock"}
    # The API's JSON mode requires the word "json" in the input itself, not only in the instructions.
    kwargs = dict(model=GEN_MODEL, instructions=system, input=user + "\n\nRespond with the JSON object only.",
                  text={"format": {"type": "json_object"}})
    if REASONING_EFFORT:
        kwargs["reasoning"] = {"effort": REASONING_EFFORT}
    last_err = None
    for attempt in range(6):
        try:
            r = client().responses.create(**kwargs)
            raw = r.output_text or ""
            meta = {"model": getattr(r, "model", GEN_MODEL), "response_id": r.id,
                    "usage": r.usage.model_dump() if getattr(r, "usage", None) else None}
            return parse_json(raw), raw, meta
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e).lower()
            if "reasoning" in msg and "reasoning" in kwargs and ("unsupported" in msg or "not supported" in msg):
                kwargs.pop("reasoning")  # model without reasoning support
                continue
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                print(f"LLM request rejected ({e}); not retrying")  # a bad request will not succeed on retry
                break
            wait = 2 ** attempt
            print(f"LLM error ({e}); retry in {wait}s")
            time.sleep(wait)
    return None, f"ERROR: {last_err}", {"model": GEN_MODEL, "error": str(last_err)}


def parse_json(raw):
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:  # noqa: BLE001
                return None
    return None


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
