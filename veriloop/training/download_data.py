# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Download the public datasets: VitaminC (and its pages), DeepResearch Bench queries.

    python -m training.download_data
VitaminC comes from the authors' site on GitHub (no Hugging Face account needed); FEVER is read through the
Hugging Face `datasets` library on first use.
"""
from __future__ import annotations

import io
import subprocess
import urllib.request
import zipfile
from pathlib import Path

VITAMINC = "https://github.com/TalSchuster/talschuster.github.io/raw/master/static/vitaminc.zip"
DRB = "https://github.com/Ayanami0730/deep_research_bench.git"


def main() -> None:
    out = Path("data")
    out.mkdir(exist_ok=True)
    if not (out / "vitaminc" / "train.jsonl").exists():
        print("downloading VitaminC ...")
        data = urllib.request.urlopen(VITAMINC, timeout=120).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(out)
    if not Path("ext/deep_research_bench").exists():
        Path("ext").mkdir(exist_ok=True)
        try:
            subprocess.run(["git", "clone", "--depth", "1", DRB, "ext/deep_research_bench"], check=False)
        except FileNotFoundError:
            print("git not installed; skipping DeepResearch Bench (only needed for evaluation)")
    print("ok:", sorted(p.name for p in (out / "vitaminc").glob("*.jsonl")))


if __name__ == "__main__":
    main()
