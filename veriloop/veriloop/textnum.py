# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Numbers, dates and comparisons in claims and evidence.

Research agents most often go wrong in a single detail: a number, a year, a date or a comparison. This module
extracts those quantities with their units and hedges so that we can

* tell a trained verifier which numbers of a claim are missing from the evidence (match features, markers);
* run cheap deterministic checks before any model is called (``veriloop.rules``);
* generate realistic errors for training and testing (``training.hard_negatives``, ``evaluation.inject``).

Everything here is pure Python and fast (no model calls), because it runs on every claim.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9
SCALES = {
    "hundred": 1e2, "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "mln": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "tn": 1e12, "lakh": 1e5, "crore": 1e7,
}
WORD_NUMS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}
WORD_NUMS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                  "dozen": 12, "half": 0.5, "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5})
CURRENCY = {"$": "usd", "us$": "usd", "€": "eur", "£": "gbp", "¥": "jpy", "₹": "inr"}
CURRENCY_WORDS = {"dollars": "usd", "dollar": "usd", "usd": "usd", "euros": "eur", "euro": "eur", "eur": "eur",
                  "pounds": "gbp", "gbp": "gbp", "yen": "jpy", "rupees": "inr"}
PERCENT_WORDS = {"%", "percent", "per cent", "pct", "percentage points", "points"}

# Hedges that change what a number commits to. Order matters: longer phrases first.
HEDGES = [
    ("more than", ">"), ("greater than", ">"), ("over", ">"), ("above", ">"), ("exceeding", ">"), ("exceeds", ">"),
    ("in excess of", ">"), ("upwards of", ">"), ("at least", ">="), ("no less than", ">="), ("not less than", ">="),
    ("minimum of", ">="), ("less than", "<"), ("fewer than", "<"), ("under", "<"), ("below", "<"),
    ("at most", "<="), ("no more than", "<="), ("not more than", "<="), ("up to", "<="), ("maximum of", "<="),
    ("about", "~"), ("around", "~"), ("approximately", "~"), ("roughly", "~"), ("nearly", "~"), ("almost", "~"),
    ("circa", "~"), ("some", "~"), ("an estimated", "~"), ("estimated", "~"), ("close to", "~"), ("c.", "~"),
    ("ca.", "~"), ("~", "~"), ("between", "range"), ("exactly", "="), ("precisely", "="),
]
_HEDGE_RE = re.compile(r"(?:^|\b|(?<=\s))(" + "|".join(re.escape(h) for h, _ in HEDGES) + r")\s*$", re.I)

NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_QTY_RE = re.compile(
    rf"(?P<cur>US\$|[$€£¥₹])?\s?(?P<num>{NUM})(?:\s?(?P<pct>%|percent\b|per cent\b|pct\b|percentage points\b))?"
    rf"(?:\s?(?P<scale>hundred|thousand|million|billion|trillion|mln|mn|bn|tn|lakh|crore|k|m|b)\b)?"
    rf"(?:\s?(?P<pct2>%|percent\b|per cent\b))?"
    rf"(?:\s?(?P<curw>dollars|dollar|usd|euros|euro|eur|pounds|gbp|yen|rupees)\b)?",
    re.I,
)
_DATE_DMY = re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>[A-Za-z]{3,9})\.?,?\s+(?P<y>\d{4})\b")
_DATE_MDY = re.compile(r"\b(?P<m>[A-Za-z]{3,9})\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?\s*,?\s+(?P<y>\d{4})\b")
_DATE_MY = re.compile(r"\b(?P<m>[A-Za-z]{3,9})\.?\s+(?:of\s+)?(?P<y>\d{4})\b")
_DATE_ISO = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")
_WORDNUM_RE = re.compile(r"\b(" + "|".join(sorted(WORD_NUMS, key=len, reverse=True)) + r")\b(?:\s+(" +
                         "|".join(k for k in SCALES if len(k) > 2) + r")\b)?", re.I)


@dataclass
class Quantity:
    """One number-like expression found in text."""

    value: float
    raw: str
    kind: str  # number | percent | money | year | date
    start: int
    end: int
    unit: str | None = None  # currency code, or None
    hedge: str = "="  # = > >= < <= ~ range
    upper: float | None = None  # for ranges ("between 10 and 20")
    date: tuple[int, int | None, int | None] | None = None  # (year, month, day)
    context: list[str] = field(default_factory=list)

    @property
    def canonical(self) -> str:
        if self.kind == "date" and self.date:
            y, m, d = self.date
            return f"{y:04d}" + (f"-{m:02d}" if m else "") + (f"-{d:02d}" if d else "")
        return fmt_value(self.value)


def fmt_value(v: float) -> str:
    if v == int(v) and abs(v) < 1e16:
        return str(int(v))
    return f"{v:.6g}"


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _hedge_before(text: str, start: int) -> str:
    m = _HEDGE_RE.search(text[max(0, start - 24): start])
    if not m:
        return "="
    phrase = m.group(1).lower()
    for h, op in HEDGES:
        if phrase == h:
            return op
    return "="


TIME_UNITS = {"second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "month",
              "months", "year", "years", "decade", "decades", "season", "seasons", "night", "nights"}


def _duration_fix(text: str, start: int, end: int, hedge: str) -> str:
    """'over ten weeks' / 'over 3 days' usually means a span of time, not 'more than'."""
    if hedge in (">", "<"):
        before = text[max(0, start - 8): start].lower().strip()
        nxt = re.match(r"\s*([A-Za-z]+)", text[end:])
        if before.endswith(("over", "across", "during")) and nxt and nxt.group(1).lower() in TIME_UNITS:
            return "="
    return hedge


_STOP = set("""a an the of in on at to for by with from and or as is was were be been are its it this that these those
which who whom whose than then into over under about around more less most least per cent percent""".split())


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-']+", text.lower()) if w not in _STOP and len(w) > 2]


def _context(text: str, start: int, end: int, width: int = 6) -> list[str]:
    left = content_words(text[max(0, start - 80): start])[-width:]
    right = content_words(text[end: end + 80])[:width]
    return left + right


def extract_quantities(text: str) -> list[Quantity]:
    """Dates first (so their parts aren't read as plain numbers), then numbers, percents, money and years."""
    out: list[Quantity] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for rx in (_DATE_ISO, _DATE_DMY, _DATE_MDY, _DATE_MY):
        for m in rx.finditer(text):
            if not free(m.start(), m.end()):
                continue
            mon = m.group("m")
            mo = int(mon) if mon.isdigit() else MONTHS.get(mon.lower().rstrip("."))
            if not mo or not 1 <= mo <= 12:
                continue
            y = int(m.group("y"))
            if not 1000 <= y <= 2100:
                continue
            d = int(m.group("d")) if "d" in m.groupdict() and m.group("d") else None
            if d is not None and not 1 <= d <= 31:
                continue
            q = Quantity(value=float(y), raw=m.group(0), kind="date", start=m.start(), end=m.end(),
                         hedge=_hedge_before(text, m.start()), date=(y, mo, d))
            q.context = _context(text, q.start, q.end)
            out.append(q)
            taken.append((m.start(), m.end()))

    for m in _QTY_RE.finditer(text):
        if not free(m.start("num"), m.end("num")):
            continue
        raw_num = m.group("num")
        # skip pieces of identifiers like "COVID-19", "A320", "3D"
        before = text[m.start("num") - 1] if m.start("num") > 0 else " "
        after = text[m.end("num")] if m.end("num") < len(text) else " "
        before2 = text[m.start("num") - 2] if m.start("num") > 1 else " "
        if before.isalpha() or (before == "-" and before2.isalnum()) or (
                after.isalpha() and not m.group("scale") and not m.group("pct")):
            continue
        value = _num(raw_num)
        scale = (m.group("scale") or "").lower()
        if scale in ("m", "b", "k") and not m.group("cur") and not m.group("curw"):
            # "5 m" is more often metres than millions without a currency
            scale = "" if scale == "m" else scale
        if scale:
            value *= SCALES[scale]
        pct = m.group("pct") or m.group("pct2")
        cur = m.group("cur") or ""
        curw = (m.group("curw") or "").lower()
        if pct:
            kind, unit = "percent", None
        elif cur or curw:
            kind, unit = "money", CURRENCY.get(cur.lower(), CURRENCY_WORDS.get(curw))
        elif re.fullmatch(r"(1[5-9]|20)\d\d", raw_num) and not scale:
            kind, unit = "year", None
        else:
            kind, unit = "number", None
        start = m.start("cur") if m.group("cur") else m.start("num")
        end = m.end()
        while end > start and text[end - 1].isspace():
            end -= 1
        q = Quantity(value=value, raw=text[start:end], kind=kind, start=start, end=end, unit=unit,
                     hedge=_duration_fix(text, start, end, _hedge_before(text, start)))
        q.context = _context(text, start, end)
        out.append(q)
        taken.append((m.start("num"), m.end("num")))

    for m in _WORDNUM_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        w = m.group(1).lower()
        if w in ("first", "second", "half", "some"):  # too ambiguous as quantities
            continue
        value = float(WORD_NUMS[w])
        if m.group(2):
            value *= SCALES[m.group(2).lower()]
        q = Quantity(value=value, raw=m.group(0), kind="number", start=m.start(), end=m.end(),
                     hedge=_duration_fix(text, m.start(), m.end(), _hedge_before(text, m.start())))
        q.context = _context(text, q.start, q.end)
        out.append(q)
        taken.append((m.start(), m.end()))

    # ranges: "between 10 and 20", "10-20", "10 to 20"
    for m in re.finditer(rf"\b(?:between\s+)?({NUM})\s*(?:-|–|to|and)\s*({NUM})\b", text):
        lo, hi = _num(m.group(1)), _num(m.group(2))
        if hi > lo:
            for q in out:
                if q.start <= m.start(1) < q.end and q.kind in ("number", "percent", "money"):
                    q.hedge, q.upper = "range", hi * (q.value / lo if lo else 1)
    out.sort(key=lambda q: q.start)
    return out


def numeric_keys(text: str) -> set[str]:
    """Every canonical form of every quantity in ``text`` (for fast 'is this number in the evidence?' lookups)."""
    keys: set[str] = set()
    for q in extract_quantities(text):
        keys.add(q.canonical)
        keys.add(fmt_value(q.value))
        digits = re.sub(r"[^\d.]", "", q.raw.split()[0] if q.kind != "date" else "")
        if digits:
            keys.add(digits.rstrip(".").lstrip("0") or "0")
        if q.date:
            y, mo, d = q.date
            keys.add(str(y))
            if d:
                keys.add(str(d))
        if q.upper is not None:
            keys.add(fmt_value(q.upper))
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        keys.add(tok.replace(",", "").lstrip("0") or "0")
    return keys


def _interval(q: Quantity, as_claim: bool) -> tuple[float, float]:
    """The set of true values a quantity commits to. A claim's exact figure tolerates rounding."""
    v, inf = q.value, float("inf")
    if q.hedge == "range" and q.upper is not None:
        return (v, q.upper)
    if q.hedge == ">":
        return (math.nextafter(v, inf), inf)
    if q.hedge == ">=":
        return (v, inf)
    if q.hedge == "<":
        return (-inf, math.nextafter(v, -inf))
    if q.hedge == "<=":
        return (-inf, v)
    if q.hedge == "~":
        tol = 0.1 * abs(v)
        return (v - tol, v + tol)
    rounded = bool(re.search(r"(?i)(hundred|thousand|million|billion|trillion|\bbn\b|\bmn\b|\bk\b)", q.raw)) or (
        abs(v) >= 1e4 and fmt_value(v).endswith("000"))
    if as_claim and v != 0 and rounded:  # "9.8 million" covers 9,750,000 .. 9,850,000
        digits = len(re.sub(r"[^\d]", "", fmt_value(v)).rstrip("0")) or 1
        half = 10 ** (math.floor(math.log10(abs(v))) - digits + 1) / 2
        tol = max(half, 0.005 * abs(v))
        return (v - tol, v + tol)
    if as_claim:
        return (v, v)
    return (v, v)  # an exact figure in the evidence is taken at face value


def _date_relation(claim: Quantity, ev: Quantity) -> str:
    """entails | contradicts | unknown, for dates and years."""
    cd = claim.date or (int(claim.value), None, None)
    ed = ev.date or (int(ev.value), None, None)
    if claim.kind == "year" and ev.kind == "year" and claim.hedge != "=":
        a, b = int(claim.value), int(ev.value)
        ok = {">": b > a, ">=": b >= a, "<": b < a, "<=": b <= a, "~": abs(a - b) <= 1,
              "range": claim.upper is not None and a <= b <= claim.upper}.get(claim.hedge, a == b)
        return "entails" if ok and ev.hedge == "=" else ("contradicts" if not ok and ev.hedge == "=" else "unknown")
    if cd[0] != ed[0]:
        return "contradicts" if ev.hedge == "=" and claim.hedge == "=" else "unknown"
    for a, b in ((cd[1], ed[1]), (cd[2], ed[2])):
        if a and b and a != b:
            return "contradicts"
        if a and not b:
            return "unknown"  # claim is more specific than the evidence
    return "entails"


def relation(claim: Quantity, ev: Quantity) -> str:
    """How evidence quantity ``ev`` bears on claim quantity ``claim``: entails | contradicts | unknown."""
    if {claim.kind, ev.kind} & {"date"} or (claim.kind == "year" and ev.kind == "year"):
        if claim.kind in ("date", "year") and ev.kind in ("date", "year"):
            return _date_relation(claim, ev)
        return "unknown"
    if claim.unit and ev.unit and claim.unit != ev.unit:
        return "unknown"
    if (claim.kind == "percent") != (ev.kind == "percent"):
        return "unknown"
    c_lo, c_hi = _interval(claim, as_claim=True)
    e_lo, e_hi = _interval(ev, as_claim=False)
    if c_lo <= e_lo and e_hi <= c_hi:
        return "entails"
    if e_hi < c_lo or c_hi < e_lo:
        return "contradicts"
    return "unknown"


def compatible(claim: Quantity, ev: Quantity) -> bool:
    """Does evidence quantity ``ev`` establish claim quantity ``claim`` (ignoring which thing it counts)?"""
    return relation(claim, ev) == "entails"


def same_slot(a: Quantity, b: Quantity) -> bool:
    """Heuristic: do two quantities talk about the same thing? Same kind, compatible unit, shared context words."""
    kinds = {a.kind, b.kind}
    if not (a.kind == b.kind or kinds <= {"year", "date"} or kinds <= {"number", "money"}):
        return False
    if a.unit and b.unit and a.unit != b.unit:
        return False
    if a.kind in ("year", "date") or b.kind in ("year", "date"):
        return bool(set(a.context) & set(b.context)) or True  # dates of one event are usually the same slot
    return len(set(a.context) & set(b.context)) >= 1


@dataclass
class NumericCheck:
    """Per-claim result of comparing its quantities with the evidence."""

    n_claim: int = 0
    matched: list[str] = field(default_factory=list)
    conflicts: list[tuple[str, str]] = field(default_factory=list)  # (claim value, evidence value)
    missing: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.n_claim == 0:
            return "none"
        if self.conflicts:
            return "conflict"
        if self.missing:
            return "missing"
        return "match"

    def to_dict(self) -> dict:
        return {"status": self.status, "n": self.n_claim, "matched": self.matched, "conflicts": self.conflicts,
                "missing": self.missing}


def check_numbers(claim: str, evidence: str) -> NumericCheck:
    cq = [q for q in extract_quantities(claim) if not (q.kind == "number" and q.value in (1, 2) and q.raw.isalpha())]
    eq = extract_quantities(evidence)
    res = NumericCheck(n_claim=len(cq))
    for q in cq:
        if any(compatible(q, e) for e in eq):
            res.matched.append(q.raw)
            continue
        rivals = [e for e in eq if same_slot(q, e) and relation(q, e) == "contradicts"]
        if rivals:
            res.conflicts.append((q.raw, rivals[0].raw))
        else:
            res.missing.append(q.raw)
    return res


# ---------------------------------------------------------------- word-level helpers (pilot model features)

WORD_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z]+(?:'[a-z]+)?|[^\sA-Za-z\d]")


def split_words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def word_number_keys(words: list[str]) -> list[set[str] | None]:
    """For each word, the canonical keys it stands for if it is a number word, else None."""
    out: list[set[str] | None] = []
    for i, w in enumerate(words):
        lw = w.lower()
        if re.fullmatch(r"[\d,]+(?:\.\d+)?", w) and any(ch.isdigit() for ch in w):
            v = _num(w)
            keys = {fmt_value(v), w.replace(",", "").lstrip("0") or "0"}
            nxt = words[i + 1].lower() if i + 1 < len(words) else ""
            if nxt in SCALES and len(nxt) > 1:
                keys.add(fmt_value(v * SCALES[nxt]))
            out.append(keys)
        elif lw in WORD_NUMS and lw not in ("first", "second", "half"):
            out.append({fmt_value(WORD_NUMS[lw])})
        elif lw in MONTHS:
            out.append({f"month:{MONTHS[lw]}"})
        else:
            out.append(None)
    return out


def text_number_keys(text: str) -> set[str]:
    keys = numeric_keys(text)
    for q in extract_quantities(text):
        if q.date and q.date[1]:
            keys.add(f"month:{q.date[1]}")
    for w in split_words(text):
        if w.lower() in MONTHS:
            keys.add(f"month:{MONTHS[w.lower()]}")
    return keys


def mark_missing_numbers(claim: str, evidence: str, left: str = "<<", right: str = ">>") -> str:
    """Wrap claim quantities that the evidence does not contain (in any normalized form) in markers."""
    ev_keys = text_number_keys(evidence)
    eq = extract_quantities(evidence)
    out, last = [], 0
    for q in extract_quantities(claim):
        present = q.canonical in ev_keys or any(compatible(q, e) for e in eq)
        if not present:
            out.append(claim[last:q.start])
            out.append(f"{left}{claim[q.start:q.end]}{right}")
            last = q.end
    out.append(claim[last:])
    return "".join(out)
