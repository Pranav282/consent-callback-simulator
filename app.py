"""Streamlit dashboard for the consent callback simulator."""

import pandas as pd
import streamlit as st

from callback_simulation import UNKNOWN, simulate_callbacks
from cohort import make_cohort
from interruptions_reasons import HUMAN_PREFERENCE, SIGNAL_LOSS, assign_interruption_reasons


def summarize(cohort: pd.DataFrame, cases: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Count actual and confirmed reasons side by side for each group."""
    counts = pd.DataFrame({
        "Participants": 1,
        "Interruptions": cohort["interrupted"].astype(int).to_numpy(),
        "Actual signal loss": cohort["actual_reason"].eq(SIGNAL_LOSS).fillna(False).astype(int).to_numpy(),
        "Actual human preference": cohort["actual_reason"].eq(HUMAN_PREFERENCE).fillna(False).astype(int).to_numpy(),
    }, index=cohort["participant_id"].to_numpy())

    # Match callbacks by ID because cases are sorted separately from the cohort.
    # Participants without an interruption contribute zero to every callback count.
    navigator = cases.set_index("participant_id")["navigator_reason"]
    counts["Confirmed signal loss"] = navigator.eq(SIGNAL_LOSS).reindex(counts.index, fill_value=False).astype(int)
    counts["Confirmed human preference"] = navigator.eq(HUMAN_PREFERENCE).reindex(counts.index, fill_value=False).astype(int)
    counts["Unknown"] = navigator.eq(UNKNOWN).reindex(counts.index, fill_value=False).astype(int)

    if group is None:
        table = counts.sum().to_frame().T
    else:
        table = counts.groupby(cohort[group].array, observed=True, dropna=False).sum()

    # Calculate the rate after grouping. Leave it undefined for groups with no interruptions.
    interruptions = table["Interruptions"]
    table["Unknown %"] = 100 * table["Unknown"] / interruptions.where(interruptions > 0)
    return table


def shade_unknown(percent: float) -> str:
    """Use the same green, amber and red scale across all tables."""
    if pd.isna(percent):
        return ""
    green, amber, red = (167, 243, 208), (254, 226, 143), (252, 129, 129)
    if percent <= 50:
        start, end, fraction = green, amber, percent / 50
    else:
        start, end, fraction = amber, red, (percent - 50) / 50
    color = "".join(f"{round(a + (b - a) * fraction):02x}" for a, b in zip(start, end))
    return f"background-color: #{color}; color: #172033"


def recommend_next_step(
    confirmed_signal_loss: int, confirmed_human_preference: int, unknown: int
) -> tuple[str, str]:
    """Suggest a next step based on what the navigator learned."""
    # Include unknowns so a majority holds even if every missing answer favors the other cause.
    total = confirmed_signal_loss + confirmed_human_preference + unknown
    if 2 * confirmed_signal_loss > total:
        return (
            "Investigate call reliability",
            f"Signal loss was reported in {confirmed_signal_loss} of {total} interruptions. "
            "It accounts for a majority regardless of the remaining unknowns. "
            "Check where calls drop and whether participants can resume the conversation.",
        )
    if 2 * confirmed_human_preference > total:
        return (
            "Explore offering a human earlier",
            f"A preference for a person was reported in {confirmed_human_preference} of "
            f"{total} interruptions. It accounts for a majority regardless of the remaining "
            "unknowns. Consider testing an earlier option to speak with a person.",
        )
    if unknown:
        return (
            "Improve follow-up before choosing a fix",
            f"{unknown} of {total} interruptions have an unknown reason. The reported "
            "counts do not establish a majority for either reason. Consider testing "
            "whether a different callback window yields more known reasons.",
        )
    return (
        "Review both interruption causes",
        f"All {total} reasons are known and the counts are tied. Consider both call "
        "reliability and an earlier option to speak with a person.",
    )


def percentage_control(label: str, key: str, default: int, step: int = 1) -> int:
    """Keep a percentage slider and its numeric entry in sync."""
    slider_key = f"{key}_slider"
    input_key = f"{key}_input"
    st.session_state.setdefault(slider_key, default)
    st.session_state.setdefault(input_key, default)

    def sync(source: str, target: str) -> None:
        value = st.session_state[source]
        if value is None or value % step:
            st.session_state[source] = st.session_state[target]
            st.session_state[f"{key}_error"] = True
        else:
            st.session_state[target] = value

    st.write(label)
    slider, entry = st.columns([3, 2], vertical_alignment="center")
    value = slider.slider(
        label, 0, 100, step=step, format="%d%%", key=slider_key,
        label_visibility="collapsed", on_change=sync, args=(slider_key, input_key),
    )
    entry.number_input(
        f"{label} (%)", 0, 100, step=step, key=input_key,
        label_visibility="collapsed", on_change=sync, args=(input_key, slider_key),
    )
    if st.session_state.pop(f"{key}_error", False):
        st.warning(f"Enter a percentage from 0 to 100 in steps of {step}.")
    return value


def main() -> None:
    st.set_page_config(page_title="Consent Callback Simulator", layout="wide")
    st.title("Consent Callback Simulator")

    with st.sidebar:
        signal_loss = percentage_control("Interruptions due to signal loss", "loss", 50, step=5)
        signal_reach = percentage_control("Callback reach for signal loss", "signal", 80)
        human_reach = percentage_control("Callback reach for human preference", "human", 20)

    cohort = assign_interruption_reasons(make_cohort(), signal_loss)
    # The cause split uses percentages, while callback reach uses probabilities from 0 to 1.
    cases = simulate_callbacks(cohort, signal_reach / 100, human_reach / 100)
    reached = int(cases["callback_reached"].sum())

    interruptions, confirmed, unknown = st.columns(3)
    interruptions.metric("Interruptions", len(cases))
    confirmed.metric("Confirmed reasons", reached)
    unknown.metric("Unknown reasons", len(cases) - reached)

    for tab, group, label in zip(
        st.tabs(["Overall", "Age band", "Race", "Ethnicity"]),
        [None, "age_band", "race", "ethnicity"],
        [None, "Age band", "Race", "Ethnicity"],
    ):
        with tab:
            table = summarize(cohort, cases, group)
            if group is not None:
                table = table.rename_axis(label).reset_index()
            st.dataframe(
                table.style.map(shade_unknown, subset=["Unknown %"]),
                hide_index=True,
                column_config={"Unknown %": st.column_config.NumberColumn(format="%.1f%%")},
            )
            if group is None:
                overall = table.iloc[0]
                title, explanation = recommend_next_step(
                    int(overall["Confirmed signal loss"]),
                    int(overall["Confirmed human preference"]),
                    int(overall["Unknown"]),
                )
                st.subheader("Suggested next step")
                st.info(f"**{title}**\n\n{explanation}")

    st.caption(
        "This simulation assumes that participants with lower trust scores are more likely "
        "to prefer a human and that every participant reached discloses their reason."
    )


if __name__ == "__main__":
    main()
