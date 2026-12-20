"""Assign Phase 2 interruption reasons to a cohort from cohort.make_cohort."""

import argparse

import numpy as np
import pandas as pd

SIGNAL_LOSS = "Signal loss"
HUMAN_PREFERENCE = "Preferred a human"
INTERRUPTION_COUNT = 20
# Each of the 20 interruptions accounts for five percentage points.
SIGNAL_LOSS_PERCENTAGES = range(0, 101, 100 // INTERRUPTION_COUNT)


def assign_interruption_reasons(
    cohort: pd.DataFrame, signal_loss_percent: int = 50, seed: int = 42
) -> pd.DataFrame:
    """Return a copy with modeled reasons populated only for interrupted participants."""
    if signal_loss_percent not in SIGNAL_LOSS_PERCENTAGES:
        raise ValueError("Signal-loss percentage must be between 0 and 100 in steps of 5.")

    interrupted = cohort["interrupted"]
    if len(cohort) != 100 or cohort["participant_id"].nunique() != 100:
        raise ValueError("Expected 100 unique participants.")
    if not interrupted.isin([True, False]).all() or interrupted.sum() != INTERRUPTION_COUNT:
        raise ValueError("Expected exactly 20 interruptions.")

    candidates = cohort.loc[interrupted.astype(bool), ["participant_id", "trust_score"]]
    candidates = candidates.sort_values("participant_id").reset_index(drop=True)
    if not candidates["trust_score"].between(0, 1).all():
        raise ValueError("Interrupted participants must have trust scores between 0 and 1.")

    # Fixed draws keep the ranking stable as the requested split changes.
    rng = np.random.default_rng(seed)
    # Lower trust raises the chance of ranking among those who prefer a human.
    priority = 1 - candidates["trust_score"] + rng.uniform(0, 1, len(candidates))
    human_count = INTERRUPTION_COUNT * (100 - int(signal_loss_percent)) // 100
    human_ids = candidates.loc[
        priority.sort_values(ascending=False, kind="stable").index[:human_count],
        "participant_id",
    ]

    # Leave uninterrupted calls blank. Unknown is reserved for unsuccessful callbacks.
    result = cohort.copy()
    result["actual_reason"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result.loc[interrupted.astype(bool), "actual_reason"] = SIGNAL_LOSS
    result.loc[result["participant_id"].isin(human_ids), "actual_reason"] = HUMAN_PREFERENCE
    return result


def main() -> None:
    from cohort import make_cohort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal-loss-percent", type=int, default=50,
                        choices=SIGNAL_LOSS_PERCENTAGES, metavar="0–100")
    args = parser.parse_args()

    result = assign_interruption_reasons(make_cohort(), args.signal_loss_percent)
    interrupted = result.dropna(subset=["actual_reason"])
    columns = ["participant_id", "age_band", "race", "ethnicity", "trust_score", "actual_reason"]
    print(interrupted[columns].to_string(index=False))
    print(interrupted["actual_reason"].value_counts().reindex(
        [SIGNAL_LOSS, HUMAN_PREFERENCE], fill_value=0
    ).to_string())


if __name__ == "__main__":
    main()
