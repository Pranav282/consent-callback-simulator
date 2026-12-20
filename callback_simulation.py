"""Simulate navigator callbacks for the interrupted participants."""

import argparse

import numpy as np
import pandas as pd

from interruptions_reasons import (
    HUMAN_PREFERENCE,
    INTERRUPTION_COUNT,
    SIGNAL_LOSS,
    SIGNAL_LOSS_PERCENTAGES,
    assign_interruption_reasons,
)

UNKNOWN = "Unknown"


def simulate_callbacks(
    cohort: pd.DataFrame,
    signal_loss_reach: float,
    human_preference_reach: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Return the 20 interrupted cases with callback outcomes and navigator reasons."""
    probabilities = {
        SIGNAL_LOSS: signal_loss_reach,
        HUMAN_PREFERENCE: human_preference_reach,
    }
    if any(not 0 <= probability <= 1 for probability in probabilities.values()):
        raise ValueError("Callback reach probabilities must be between 0 and 1.")

    cases = cohort.loc[cohort["interrupted"].astype(bool)].copy()
    if (
        len(cases) != INTERRUPTION_COUNT
        or cases["participant_id"].nunique() != INTERRUPTION_COUNT
        or not cases["actual_reason"].isin(probabilities).all()
    ):
        raise ValueError("Expected 20 unique interrupted participants with valid reasons.")

    # Draw in participant order so a row shuffle or a slider change keeps draws fixed.
    cases = cases.sort_values("participant_id", ignore_index=True)
    draws = np.random.default_rng(seed).random(len(cases))
    cases["callback_reached"] = draws < cases["actual_reason"].map(probabilities)
    # Keep the simulated cause for comparison. Only reached participants disclose it.
    cases["navigator_reason"] = cases["actual_reason"].where(cases["callback_reached"], UNKNOWN)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal-loss-percent", type=int, default=50,
                        choices=SIGNAL_LOSS_PERCENTAGES, metavar="0–100")
    parser.add_argument("--signal-loss-reach", type=float, default=0.8, metavar="0–1")
    parser.add_argument("--human-preference-reach", type=float, default=0.2, metavar="0–1")
    args = parser.parse_args()

    from cohort import make_cohort

    cohort = assign_interruption_reasons(make_cohort(), args.signal_loss_percent)
    try:
        cases = simulate_callbacks(cohort, args.signal_loss_reach, args.human_preference_reach)
    except ValueError as error:
        parser.error(str(error))

    counts = pd.crosstab(cases["actual_reason"], cases["navigator_reason"])
    # Keep the same rows and columns even when a scenario produces zero cases in a category.
    counts = counts.reindex(
        index=[SIGNAL_LOSS, HUMAN_PREFERENCE],
        columns=[SIGNAL_LOSS, HUMAN_PREFERENCE, UNKNOWN],
        fill_value=0,
    )
    counts["Actual total"] = counts.sum(axis=1)
    print(counts.to_string())


if __name__ == "__main__":
    main()
