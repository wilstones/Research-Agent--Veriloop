# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
import json
import random
from pathlib import Path

import pytest

from training.hard_negatives import perturb

PILOT = Path("models/pilot/model.pt")


def test_hard_negatives_change_one_detail():
    rng = random.Random(1)
    ev = "Columbia Pictures will release the film on November 20, 2015. Revenue rose 14% to $9.8 billion."
    out = perturb("Columbia Pictures will release the film on November 20, 2015.", ev, rng, ["date"])
    assert out and out[0] != "Columbia Pictures will release the film on November 20, 2015." and out[1] == "date"
    out = perturb("Columbia Pictures will release the film on November 20, 2015.", ev, rng, ["entity"],
                  ["Universal Pictures"])
    assert out and out[0].startswith("Universal Pictures")


@pytest.mark.skipif(not PILOT.exists(), reason="pilot model not trained")
def test_pilot_reads_the_evidence():
    from verifier.predict import Verifier

    v = Verifier("models/pilot")
    claim = "The movie will be released on 25 November 2015 ."
    a = v.check(claim, "Columbia Pictures will release the film on November 25 , 2015 .")
    b = v.check(claim, "Columbia Pictures will release the film on November 20 , 2015 .")
    assert a["probs"]["SUPPORTS"] > b["probs"]["SUPPORTS"]
    cfg = json.loads(Path("models/pilot/config.json").read_text())
    assert cfg["parameters"] == 7356675
