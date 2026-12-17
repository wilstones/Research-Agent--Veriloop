# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
from veriloop.claims import apply_policy, extract_claims
from veriloop.textnum import check_numbers, extract_quantities, mark_missing_numbers
from veriloop.types import Verdict


def test_number_relations():
    assert check_numbers("The market grew 40% in 2024.", "The market grew 14% in 2024.").status == "conflict"
    assert check_numbers("Population of more than 540,000 in 2017", "population of 545,500 as of 2017").status == "match"
    assert check_numbers("Revenue was 9.8 million dollars", "revenue of $9,812,000").status == "match"
    assert check_numbers("Revenue was 9.8 million dollars", "revenue of $9,912,000").status == "conflict"
    # 'under 23.5m' is not settled by 'more than 23m' (unknown, not a contradiction)
    assert check_numbers("made under 23.5 million sales", "more than 23 million sales").status == "missing"
    # 'over eight weeks' is a duration, not 'more than eight'
    assert check_numbers("Filming took place over eight weeks.", "Shooting lasted eight weeks.").status == "match"


def test_dates():
    assert check_numbers("released on 25 November 2015", "release on November 20, 2015").status == "conflict"
    assert check_numbers("released on 25 November 2015", "release on November 25, 2015").status == "match"
    assert check_numbers("released in November 2015", "released on November 20, 2015").status == "match"
    assert check_numbers("released on November 20, 2015", "released in November 2015").status == "missing"
    q = extract_quantities("On March 3, 2021 about 3,400 jobs and $1.2 billion; COVID-19.")
    kinds = [(x.kind, x.canonical) for x in q]
    assert ("date", "2021-03-03") in kinds and ("money", "1200000000") in kinds and not any(c == "19" for _, c in kinds)


def test_markers():
    assert mark_missing_numbers("The market grew 40% in 2024.", "grew 14% in 2024") == "The market grew <<40%>> in 2024."


REPORT = """# Title

The movie will be released on 25 November 2015 [1]. Columbia Pictures will release the film [1, 2]. It was approx. 3.5 hrs e.g. long.

- Good Universe and Point Grey Pictures are producing the film [2].
- Another item with enough words here [1].

## Sources

1. [a](https://a.com)
2. [b](https://b.org)
"""
REFS = [{"n": 1, "url": "https://a.com"}, {"n": 2, "url": "https://b.org"}]


def test_extract_and_policy():
    cl = extract_claims(REPORT, REFS)
    assert [c.text for c in cl][:2] == ["The movie will be released on 25 November 2015.",
                                         "Columbia Pictures will release the film."]
    assert cl[1].urls == ["https://a.com", "https://b.org"] and cl[1].context.startswith("Title")
    assert all("Sources" not in c.text for c in cl)
    bad = [Verdict(0, "", [], "REFUTES", 0.9, False, "x"), Verdict(2, "", [], "NOT ENOUGH INFO", 0.9, False, "x")]
    flagged = apply_policy(REPORT, bad, cl, "flag")
    assert flagged.count("[unverified]") == 2
    removed = apply_policy(REPORT, bad, cl, "remove")
    assert "25 November" not in removed and "Good Universe" not in removed and "- Another item" in removed
