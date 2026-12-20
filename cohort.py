import numpy as np
import pandas as pd


def make_cohort(seed: int = 42) -> pd.DataFrame:
    # A single seed makes both the participant data and interruptions reproducible.
    rng = np.random.default_rng(seed)
    n_participants = 100
    n_interruptions = 20

    # Sample demographics and trust independently so the model imposes no link between them.
    participants = pd.DataFrame({
        "participant_id": [f"P{i:03d}" for i in range(1, n_participants + 1)],
        "age": rng.integers(18, 81, size=n_participants),
        "race": rng.choice(
            ["Asian", "Black", "White", "Multiracial", "Another race"],
            size=n_participants,
        ),
        "ethnicity": rng.choice(
            ["Hispanic or Latino", "Not Hispanic or Latino"],
            size=n_participants,
        ),
        # Beta(2, 2) favors scores near 0.5 over values near 0 or 1.
        "trust_score": rng.beta(2, 2, size=n_participants),
    })

    # Each band excludes its upper edge, so the final edge of 81 includes age 80.
    participants["age_band"] = pd.cut(
        participants["age"],
        bins=[18, 35, 50, 65, 81],
        labels=["18–34", "35–49", "50–64", "65–80"],
        right=False,
    )

    # Sample without replacement so exactly 20 distinct participants are interrupted.
    interrupted_rows = rng.choice(
        participants.index, size=n_interruptions, replace=False
    )
    participants["interrupted"] = participants.index.isin(interrupted_rows)

    return participants


if __name__ == "__main__":
    cohort = make_cohort()

    # Check the assumptions used by the reason assignment and callback steps.
    assert len(cohort) == 100
    assert cohort["participant_id"].is_unique
    assert cohort["interrupted"].sum() == 20
    assert cohort["trust_score"].between(0, 1).all()

    print(cohort.head().round({"trust_score": 2}).to_string(index=False))

    # Each row represents one call. Summing the boolean flag counts interrupted calls.
    for demographic in ["age_band", "race", "ethnicity"]:
        summary = cohort.groupby(demographic, observed=True).agg(
            called=("participant_id", "size"),
            interrupted=("interrupted", "sum"),
            min_trust=("trust_score", "min"),
            max_trust=("trust_score", "max"),
        )
        print(f"\nBreakdown by {demographic}")
        print(summary.round(2).to_string())
