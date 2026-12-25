"""Qualify the viewer file trained with more frequent hidden goal changes."""

import numpy as np

from . import cohort, duration_fixed, installed

ROOT = cohort.FOLDER / "frequency-fixed"
FILE = ROOT / "visits.npz"
STARTS = np.arange(1120000, 1120096).reshape(12, 8)
PRESETS = {
    **{k: installed.PRESETS[k] for k in (*installed.CONTROLS, "changing")},
    "long_mixed": duration_fixed.PRESETS["long_mixed"],
    "long_changing": "r12-long-changing",
}
CANDIDATE = "long_changing"
STUDY = installed.Comparison(FILE, STARTS, PRESETS, duration_fixed.direct_file)


def validate():
    return installed.validate(STUDY)


def summary(study=STUDY):
    return duration_fixed.summary(study, candidate=CANDIDATE)


def results(study):
    guard = study["guards"][CANDIDATE + "-rank"]
    difference = guard["changes"]["reversal"]
    veto = "triggered" if "reversal" in guard["decision"]["losses"] else "did not trigger"
    return duration_fixed.report(
        study,
        STUDY,
        title="# Does more practice with hidden goal changes repair the live reversal loss?",
        links="[Study and criteria](frequency-fixed-design.md) · [Independent fits](frequency.md) · [Previous fixed files](duration-fixed.md)",
        history="Long Changing and Long Mixed continued from the same parent with the same training budget. Changing came from a different training seed.",
        finding=(
            f"After reversal, Long Changing scored {study['means'][CANDIDATE]['reversal']:.4f} "
            f"and Rank scored {study['means']['rank']['reversal']:.4f}. "
            f"The difference was {difference['gain']:+.4f} with a 95% interval "
            f"from {difference['low']:+.4f} to {difference['high']:+.4f}. "
            f"Long Changing lost {difference['negative']} of the twelve groups. This {veto} the reversal veto."
        ),
    )


def main():
    duration_fixed.run(STUDY, __doc__)


if __name__ == "__main__":
    main()
