# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Hard negatives and error injection: change exactly one detail of a supported claim.

These are the mistakes research agents make with a correct-looking citation: a wrong number, year, date,
percentage, name, a flipped comparison, a dropped negation, or a broadened scope. Used for

* Stage-2 training data (``python -m training.hard_negatives``): VitaminC SUPPORTS pairs -> REFUTES pairs;
* the error-injection benchmark (``evaluation/inject.py``), where planted errors have known ground truth.

Edits that would not make the claim false are skipped: hedged numbers ("more than", "about"), ranges, and
entity swaps where the new name also appears in the evidence.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from veriloop.textnum import MONTHS, extract_quantities, fmt_value, numeric_keys

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
COMPARATIVES = [("more than", "less than"), ("larger", "smaller"), ("largest", "smallest"), ("higher", "lower"),
                ("highest", "lowest"), ("increased", "decreased"), ("rose", "fell"), ("gained", "lost"),
                ("before", "after"), ("first", "last"), ("most", "least"), ("won", "lost"), ("older", "younger")]
SCOPE = [("some", "all"), ("several", "all"), ("one of the", "the"), ("a", "the only"), ("may", "will"),
         ("can", "always"), ("often", "always"), ("partly", "entirely")]
NEG = re.compile(r"\b(is not|was not|are not|were not|did not|does not|has not|have not|never|cannot)\b", re.I)
NEG_UNDO = {"is not": "is", "was not": "was", "are not": "are", "were not": "were", "did not": "did", "does not": "does",
            "has not": "has", "have not": "have", "never": "always", "cannot": "can"}
PROPER = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b")


def _new_value(v: float, kind: str, rng: random.Random) -> float:
    if kind == "year":
        return v + rng.choice([-3, -2, -1, 1, 2, 3])
    if kind == "percent":
        return round(v * rng.choice([0.5, 0.7, 1.4, 2.0]), 1 if v != int(v) else 0) or v + 5
    f = rng.choice([0.5, 0.6, 0.75, 1.3, 1.5, 2.0])
    nv = v * f
    return round(nv) if v == int(v) and abs(v) >= 1 else round(nv, 2)


def _render(raw_num: str, new: float) -> str:
    if "," in raw_num and new >= 1000:
        return f"{int(round(new)):,}"
    if "." in raw_num:
        dec = len(raw_num.split(".")[-1])
        return f"{new:.{dec}f}"
    return fmt_value(new)


def change_number(claim: str, evidence: str, rng: random.Random) -> tuple[str, str] | None:
    qs = [q for q in extract_quantities(claim) if q.hedge == "=" and q.kind in ("number", "percent", "money", "year")
          and q.canonical in numeric_keys(evidence)]
    if not qs:
        return None
    q = rng.choice(qs)
    m = re.search(r"\d[\d,]*(?:\.\d+)?", q.raw)
    if not m:
        return None
    digits = m.group(0)
    v = float(digits.replace(",", ""))
    new = _new_value(v, q.kind, rng)
    txt = _render(digits, new)
    if txt == digits:
        return None
    return claim[: q.start] + q.raw.replace(digits, txt, 1) + claim[q.end:], ("year" if q.kind == "year" else q.kind)


def change_date(claim: str, evidence: str, rng: random.Random) -> tuple[str, str] | None:
    qs = [q for q in extract_quantities(claim) if q.kind == "date" and q.date and q.hedge == "="]
    if not qs:
        return None
    q = rng.choice(qs)
    y, mo, d = q.date
    raw = q.raw
    if d and rng.random() < 0.6:
        nd = d + rng.choice([-5, -3, -1, 1, 3, 5])
        if not 1 <= nd <= 28:
            nd = 28 if nd > 28 else 1
        new = re.sub(rf"\b{d}\b", str(nd), raw, count=1)
    elif mo:
        names = [k for k, v in MONTHS.items() if v == mo]
        nm = MONTH_NAMES[(mo - 1 + rng.choice([-2, -1, 1, 2])) % 12]
        new = raw
        for n in sorted(names, key=len, reverse=True):
            new2 = re.sub(rf"(?i)\b{n}\b", nm if len(n) > 3 else nm[:3], raw, count=1)
            if new2 != raw:
                new = new2
                break
    else:
        return None
    if new == raw:
        return None
    return claim[: q.start] + new + claim[q.end:], "date"


def swap_entity(claim: str, evidence: str, rng: random.Random, pool: list[str]) -> tuple[str, str] | None:
    spans = [(q.start, q.end) for q in extract_quantities(claim)]
    skip = {k.lower() for k in MONTHS} | {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
    ents = [m for m in PROPER.finditer(claim)
            if (m.start() > 0 or " " in m.group(1)) and m.group(1).lower() in evidence.lower()
            and m.group(1).split()[0].lower() not in skip
            and not any(a <= m.start() < b for a, b in spans)]
    if not ents or not pool:
        return None
    m = rng.choice(ents)
    for _ in range(10):
        new = rng.choice(pool)
        if new.lower() != m.group(1).lower() and new.lower() not in evidence.lower() and new.lower() not in claim.lower():
            return claim[: m.start()] + new + claim[m.end():], "entity"
    return None


def flip_comparison(claim: str, evidence: str, rng: random.Random) -> tuple[str, str] | None:
    opts = []
    for a, b in COMPARATIVES:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"\b{re.escape(x)}\b", claim, re.I):
                opts.append((x, y))
    if not opts:
        return None
    x, y = rng.choice(opts)
    return re.sub(rf"\b{re.escape(x)}\b", y, claim, count=1, flags=re.I), "comparison"


def flip_negation(claim: str, evidence: str, rng: random.Random) -> tuple[str, str] | None:
    m = NEG.search(claim)
    if m:
        return claim[: m.start()] + NEG_UNDO[m.group(1).lower()] + claim[m.end():], "negation"
    m = re.search(r"\b(is|was|are|were|has|have)\b", claim)
    if m and not NEG.search(evidence):
        return claim[: m.end()] + " not" + claim[m.end():], "negation"
    return None


def broaden_scope(claim: str, evidence: str, rng: random.Random) -> tuple[str, str] | None:
    for a, b in SCOPE:
        if re.search(rf"\b{re.escape(a)}\b", claim) and not re.search(rf"\b{re.escape(b)}\b", evidence, re.I):
            return re.sub(rf"\b{re.escape(a)}\b", b, claim, count=1), "scope"
    return None


GENERATORS = {"number": change_number, "date": change_date, "comparison": flip_comparison, "negation": flip_negation,
              "scope": broaden_scope}


def perturb(claim: str, evidence: str, rng: random.Random, kinds: list[str], pool: list[str] | None = None
            ) -> tuple[str, str] | None:
    order = list(kinds)
    rng.shuffle(order)
    for k in order:
        out = swap_entity(claim, evidence, rng, pool or []) if k == "entity" else GENERATORS[k](claim, evidence, rng)
        if out and out[0] != claim:
            return out
    return None


def entity_pool(rows: list[dict], n: int = 5000) -> list[str]:
    seen: dict[str, int] = {}
    for r in rows[:50000]:
        for m in PROPER.finditer(r["evidence"]):
            seen[m.group(1)] = seen.get(m.group(1), 0) + 1
    return [e for e, _ in sorted(seen.items(), key=lambda kv: -kv[1])[:n]]


def main() -> None:
    p = argparse.ArgumentParser(description="Make Stage-2 hard negatives from VitaminC SUPPORTS pairs")
    p.add_argument("--data", default="data/vitaminc")
    p.add_argument("--split", default="train", help="train for Stage-2 data; test for evaluation sets")
    p.add_argument("--out", default="data/hard_negatives/train.jsonl")
    p.add_argument("--kinds", default="number,date,entity,comparison,negation")
    p.add_argument("--max", type=int, default=40000)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args()
    rng = random.Random(a.seed)
    from verifier.data import load_jsonl

    rows = load_jsonl(Path(a.data) / f"{a.split}.jsonl")
    pool = entity_pool(load_jsonl(Path(a.data) / "train.jsonl", 60000))
    kinds = a.kinds.split(",")
    out, counts = [], {}
    hedges = ("more than", "less than", "over", "under", "about", "around", "approximately", "at least", "nearly")
    for r in rows:
        if r["label"] != "SUPPORTS" or any(h in r["claim"].lower() for h in hedges):
            continue
        res = perturb(r["claim"], r["evidence"], rng, kinds, pool)
        if not res:
            continue
        claim, kind = res
        out.append({"claim": claim, "evidence": r["evidence"], "label": "REFUTES", "kind": kind,
                    "source_claim": r["claim"], "unique_id": r.get("unique_id")})
        counts[kind] = counts.get(kind, 0) + 1
        if len(out) >= a.max:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"written": len(out), "by_kind": counts, "out": a.out}))


if __name__ == "__main__":
    main()
