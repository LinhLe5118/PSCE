"""The walkthrough command (``python -m scripts.examples.walkthrough``), without its minutes-long steps."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from scripts.examples import walkthrough as W


def test_command_line_starts_in_a_fresh_process():
    out = subprocess.run([sys.executable, "-m", "scripts.examples.walkthrough", "--help"], capture_output=True,
                         text=True, cwd=W.ROOT, check=True).stdout
    assert "--out" in out and "--mdp" in out
    assert all(step in out for step in W.STEPS)


def test_output_folder_inside_artifacts_is_refused():
    target = W.ROOT / "artifacts" / "walkthrough_out"
    run = subprocess.run([sys.executable, "-m", "scripts.examples.walkthrough", "score", "--out", str(target)],
                         capture_output=True, text=True, cwd=W.ROOT)
    assert run.returncode != 0 and "outside artifacts" in run.stderr
    assert not target.exists()


def test_scores_give_the_committed_scores_of_the_walkthrough_mdp():
    scored = pd.read_csv(W.TEST1 / "scored.csv.gz")
    part = scored[scored.mdp_id == "v2t_bottleneck_004"]
    assert len(part) > 0
    brier, log_loss = W.scores(part[W.P].to_numpy(float), part.event.to_numpy(int))
    assert np.allclose(brier, part.brier, rtol=0, atol=1e-12)
    assert np.allclose(log_loss, part.log_loss, rtol=0, atol=1e-12)


def test_max_difference_aligns_rows_and_flags_missing_ones():
    new = pd.DataFrame({"k": [1, 2], "v": [0.5, 1.0]})
    old = pd.DataFrame({"k": [2, 1], "v": [1.0, 0.501]})
    assert abs(W.max_difference(new, old, ["k"], ["v"]) - 0.001) < 1e-12
    assert W.max_difference(new, old.iloc[:1], ["k"], ["v"]) == float("inf")
