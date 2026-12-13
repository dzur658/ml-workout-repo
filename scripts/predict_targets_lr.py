"""Predict next week's target weights with logistic regression.

Usage:
    uv run scripts/extract_workouts.py                 # workbook -> data/weekly/*.csv
    uv run scripts/predict_targets_lr.py               # -> data/next_week_targets_lr.csv
    uv run scripts/predict_targets_lr.py --evaluate    # also print F1, precision and recall

How it works:
    1. One question per exercise: "if you go up one weight step, will you hit the sheet's target?"
       A hit means every straight set reaches the low end of the rep range at the target RIR.
    2. Logistic regression answers it with a chance, based on your recent sessions.
    3. You go up when the chance clears a bar: the cut-off that gave the best F1 on past forecasts.
       Tuning for F1 is what stops it from always saying "same".
    4. You go down one step after two misses in a row. Otherwise you stay.

Words used below:
    capacity    reps + RIR: how many reps you could have done on a set
    needed      low end of the rep range + low end of the target RIR
    margin      capacity compared with needed: 0.10 means 10% more than needed

Loading, bodyweight and weight steps are in src/workout_targets/workout_log.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from workout_targets.workout_log import (
    BODYWEIGHT,
    MACHINES,
    PULL_UPS,
    ROOT,
    Log,
    count_recent_misses,
    load_log,
    rep_max_reps,
    step_size,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

REGULARISATION = 20.0  # higher keeps the model simpler

FIRST_FORECAST_WEEK = 16  # earlier weeks are only used for training
FIRST_SCORED_WEEK = 32  # --evaluate starts here, so the bar has past forecasts to learn from

# Two weights closer than this are the same weight (guards against rounding in the computer)
TOLERANCE = 1e-9

# Everything the model sees. All of it is known before the session starts.
FEATURES = [
    # Last session
    "last_margin",
    "last_worst_margin",  # margin on the weakest set
    "last_rir",
    "last_final_set_rir",
    "last_drop_off",  # capacity lost between the first and last set
    "last_hit",
    # Longer history
    "margin_2_ago",
    "margin_3_ago",
    "average_margin",
    "average_rir",
    "capacity_spread",  # how inconsistent the last 6 sessions were
    "recent_hit_rate",
    # Change in estimated one-rep max over the last 1, 3 and 6 sessions
    "strength_trend_1",
    "strength_trend_3",
    "strength_trend_6",
    # Weight history
    "sessions_at_weight",
    "recent_increase_rate",
    "weeks_since_last",
    # How all lifts went recently, compared with each lift's own usual level
    "form_last_week",
    "form_last_3_weeks",
    # The exercise and the size of the jump
    "rep_range_width",
    "is_machine",
    "step_percent",
]


# ---------------------------------------------------------------------------
# Step 1: one row per session
# ---------------------------------------------------------------------------


def summarise_sessions(log: Log) -> pd.DataFrame:
    """One row per exercise per week, from straight sets only (mini-sets have no usable RIR)."""
    straight_sets = log.sets[~log.sets["is_mini"]].sort_values(["ex", "week", "set_no"])

    sessions = straight_sets.groupby(["ex", "week"]).agg(
        exercise=("exercise", "first"),
        load=("load", "first"),
        capacity=("capacity", "mean"),
        worst_capacity=("capacity", "min"),
        first_set_capacity=("capacity", "first"),
        final_set_capacity=("capacity", "last"),
        rir=("rir", "mean"),
        final_set_rir=("rir", "last"),
        reps_low=("target_reps_low", "first"),
        reps_high=("target_reps_high", "first"),
        target_rir=("target_rir_low", "first"),
    )
    return sessions.reset_index()


def add_upcoming_week(sessions: pd.DataFrame, upcoming_week: int) -> pd.DataFrame:
    """Add an empty row per exercise for the week to predict.

    Its results are blank, but its features get built exactly like those of any past week.
    """
    sheet_columns = ["ex", "exercise", "reps_low", "reps_high", "target_rir"]
    latest_sessions = sessions.sort_values("week").groupby("ex").tail(1)
    upcoming = latest_sessions[sheet_columns].assign(week=upcoming_week)
    return pd.concat([sessions, upcoming], ignore_index=True)


# ---------------------------------------------------------------------------
# Step 2: features and the answer to learn
# ---------------------------------------------------------------------------


def add_features(sessions: pd.DataFrame) -> pd.DataFrame:
    """Add the model's inputs, and the answer it learns to predict (`would_hit`)."""
    table = sessions.sort_values(["ex", "week"]).reset_index(drop=True)

    # Describe how each session went
    happened = table["capacity"].notna()
    table["needed"] = table["reps_low"] + table["target_rir"]
    table["hit"] = (table["worst_capacity"] >= table["needed"]).astype(float).where(happened)
    table["margin"] = table["capacity"] / table["needed"] - 1
    table["worst_margin"] = table["worst_capacity"] / table["needed"] - 1
    table["drop_off"] = table["first_set_capacity"] - table["final_set_capacity"]

    # Estimated one-rep max (Epley formula). On a log scale, differences are % changes.
    table["log_one_rep_max"] = np.log(table["load"] * (1 + table["capacity"] / 30))

    # These helpers look back within one exercise. All of them skip the current session, which is
    # what keeps its own result out of its features.
    by_exercise = table.groupby("ex")

    def sessions_ago(column: str, count: int) -> pd.Series:
        return by_exercise[column].shift(count)

    def over_last(session_count: int, column: str, statistic: str) -> pd.Series:
        return by_exercise[column].transform(
            lambda values: values.shift(1).rolling(session_count, min_periods=2).agg(statistic)
        )

    def weighted_average(column: str, halflife: int) -> pd.Series:
        """Average of all past sessions, where a session counts half as much every `halflife`."""
        return by_exercise[column].transform(
            lambda values: values.shift(1).ewm(halflife=halflife).mean()
        )

    # Last session
    for column in ["margin", "worst_margin", "rir", "final_set_rir", "drop_off", "hit"]:
        table[f"last_{column}"] = sessions_ago(column, 1)

    # Longer history
    table["margin_2_ago"] = sessions_ago("margin", 2)
    table["margin_3_ago"] = sessions_ago("margin", 3)
    table["average_margin"] = weighted_average("margin", halflife=3)
    table["average_rir"] = weighted_average("rir", halflife=4)
    table["capacity_spread"] = over_last(6, "capacity", "std")
    table["recent_hit_rate"] = over_last(6, "hit", "mean")

    # Strength trend: last session against 1, 3 and 6 sessions before it
    latest_max = sessions_ago("log_one_rep_max", 1)
    for count in (1, 3, 6):
        table[f"strength_trend_{count}"] = latest_max - sessions_ago("log_one_rep_max", count + 1)

    # Weight history
    table["previous_load"] = sessions_ago("load", 1)
    table["weeks_since_last"] = table["week"] - sessions_ago("week", 1)
    table["went_up"] = (table["load"] > table["previous_load"] + TOLERANCE).astype(float)
    table["recent_increase_rate"] = over_last(10, "went_up", "mean")
    table["sessions_at_weight"] = count_sessions_at_weight(table)

    # Form across all lifts
    table["form_last_week"], table["form_last_3_weeks"] = measure_form(table)

    # The exercise and the size of the jump
    table["rep_range_width"] = table["reps_high"] / table["reps_low"]
    table["is_machine"] = table["exercise"].isin(MACHINES).astype(float)
    table["step"] = table["exercise"].map(step_size)
    table["step_percent"] = table["step"] / table["previous_load"]

    # The answer to learn. A first session has no previous weight to step up from, so drop it.
    table["would_hit"] = label_step_up(table)
    return table.dropna(subset=["previous_load"]).reset_index(drop=True)


def count_sessions_at_weight(table: pd.DataFrame) -> pd.Series:
    """Sessions in a row at the same weight, up to and including the previous session."""
    # Give each run of equal weights its own number: it goes up by 1 whenever the weight changes
    run_number = table.groupby("ex")["load"].transform(
        lambda loads: (loads != loads.shift(1)).cumsum()
    )

    # Count sessions within each run, then look back one session
    position_in_run = table.groupby([table["ex"], run_number.rename("run")]).cumcount() + 1
    return position_in_run.groupby(table["ex"]).shift(1)


def measure_form(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Were you stronger or weaker than usual lately, averaged over every lift?"""
    # Compare each session with that exercise's average over the 3 sessions before it
    usual_max = table.groupby("ex")["log_one_rep_max"].transform(
        lambda values: values.shift(1).rolling(3, min_periods=1).mean()
    )
    better_than_usual = table["log_one_rep_max"] - usual_max

    # Average over all lifts each week, then move it on a week so only past weeks are used
    all_weeks = range(int(table["week"].max()) + 1)
    weekly_form = better_than_usual.groupby(table["week"]).mean().reindex(all_weeks)
    past_form = weekly_form.shift(1)

    last_week = table["week"].map(past_form)
    last_3_weeks = table["week"].map(past_form.rolling(3, min_periods=1).mean())
    return last_week, last_3_weeks


def label_step_up(table: pd.DataFrame) -> pd.Series:
    """Would one step up from the previous weight have hit the target that week? (1 or 0)"""
    stepped_up_load = table["previous_load"] + table["step"]

    # The log settles it when you hit at that weight or heavier, or missed at that weight or lighter
    proven_yes = (table["load"] >= stepped_up_load - TOLERANCE) & (table["hit"] == 1)
    proven_no = (table["load"] <= stepped_up_load + TOLERANCE) & (table["hit"] == 0)

    # Otherwise, estimate what the weakest set would have been at the stepped-up weight.
    # The rep-max formula has been a bit pessimistic on this log, so this leans towards "no".
    estimated_capacity = rep_max_reps(table["load"], table["worst_capacity"], stepped_up_load)
    estimated_yes = estimated_capacity.round() >= table["needed"]

    answer = np.select([proven_yes, proven_no], [1.0, 0.0], default=estimated_yes.astype(float))

    # The upcoming week has no answer yet
    return pd.Series(answer, index=table.index).where(table["worst_capacity"].notna())


# ---------------------------------------------------------------------------
# Step 3: the model
# ---------------------------------------------------------------------------


def fit_model(past_sessions: pd.DataFrame):
    """Fill gaps in short histories, put features on one scale, then fit logistic regression."""
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(alpha=REGULARISATION, max_iter=2000),
    )
    return model.fit(past_sessions[FEATURES], past_sessions["would_hit"])


def add_chances(table: pd.DataFrame) -> pd.DataFrame:
    """Add `chance`: how likely one step up is to work.

    Every week is forecast by a model trained only on the weeks before it. The last one is the
    upcoming week, so its model has seen the whole log.
    """
    table = table.copy()
    table["chance"] = np.nan

    for week in range(FIRST_FORECAST_WEEK, int(table["week"].max()) + 1):
        this_week = table["week"] == week
        if this_week.any():
            model = fit_model(table[table["week"] < week])
            chance_of_no_and_yes = model.predict_proba(table.loc[this_week, FEATURES])
            table.loc[this_week, "chance"] = chance_of_no_and_yes[:, 1]

    return table


# ---------------------------------------------------------------------------
# Step 4: up, same or down
# ---------------------------------------------------------------------------


def find_best_bar(past_sessions: pd.DataFrame) -> float:
    """The chance cut-off that would have given the best F1 on past forecasts.

    F1 balances going up too often against missing chances to go up. Plain accuracy would reward
    always staying the same, because that is the most common right answer.
    """
    forecasts = past_sessions.dropna(subset=["chance"])

    # Try 49 cut-offs spread across the chances seen so far
    possible_bars = np.quantile(forecasts["chance"], np.linspace(0.02, 0.98, 49))
    f1_scores = [
        f1_score(forecasts["would_hit"], forecasts["chance"] >= bar, zero_division=0)
        for bar in possible_bars
    ]
    return float(possible_bars[np.argmax(f1_scores)])


def choose_direction(table: pd.DataFrame, week: int) -> pd.DataFrame:
    """Decide up (+1), same (0) or down (-1) for every exercise in `week`, from earlier weeks."""
    past_sessions = table[table["week"] < week]
    decisions = table[table["week"] == week].copy()

    # One bar for every exercise, tuned on past forecasts
    decisions["bar"] = find_best_bar(past_sessions)

    # Count misses in a row, up to 2. (No history here means no misses.)
    misses = past_sessions.sort_values("week").groupby("ex")["hit"].apply(count_recent_misses)
    decisions["misses"] = decisions["ex"].map(misses).fillna(0).astype(int)

    # Going up comes first, then going down, and otherwise stay
    go_up = decisions["chance"] >= decisions["bar"]
    go_down = ~go_up & (decisions["misses"] == 2)
    decisions["direction"] = np.select([go_up, go_down], [1, -1], default=0)
    return decisions


# ---------------------------------------------------------------------------
# Step 5: targets and scores
# ---------------------------------------------------------------------------


def explain(decision: pd.Series) -> str:
    """A short reason for one decision."""
    if decision["direction"] == 1:
        return "a step up is likely enough to work"
    if decision["direction"] == -1:
        return "missed the target twice in a row"
    if decision["misses"] > 0:
        return "missed the target last time; repeat it"
    return "a step up is not likely enough yet"


def build_targets(log: Log, table: pd.DataFrame) -> pd.DataFrame:
    """Targets for the week after the last one logged."""
    decisions = choose_direction(table, week=len(log.weeks)).sort_values("ex")

    # Show pull-ups as added weight, the way they are logged
    bodyweight = BODYWEIGHT * (decisions["exercise"] == PULL_UPS)
    last_weight = decisions["previous_load"] - bodyweight
    change = decisions["direction"] * decisions["step"]

    reps_low = decisions["reps_low"].astype(int).astype(str)
    reps_high = decisions["reps_high"].astype(int).astype(str)

    targets = pd.DataFrame(
        {
            "week_of": (pd.Timestamp(log.weeks[-1]) + pd.Timedelta(days=7)).date(),
            "exercise": decisions["exercise"],
            "last_weight": last_weight,
            "target_weight": last_weight + change,
            "change": change,
            "rep_range": reps_low + "-" + reps_high,
            "target_rir": decisions["target_rir"].astype(int),
            "chance_step_up_works": decisions["chance"].round(2),
            "chance_needed": decisions["bar"].round(2),
            "sessions_at_last_weight": decisions["sessions_at_weight"].astype(int),
            "reason": decisions.apply(explain, axis=1),
        }
    )
    return targets.reset_index(drop=True)


def print_scores(table: pd.DataFrame, upcoming_week: int) -> None:
    """How good the go-up decision would have been in past weeks, each using only its own past."""
    scored_weeks = range(FIRST_SCORED_WEEK, upcoming_week)
    decisions = pd.concat([choose_direction(table, week) for week in scored_weeks])

    would_hit = decisions["would_hit"]
    said_up = decisions["direction"] == 1
    always_up = np.ones(len(decisions))

    print(f"\nGo-up decision, weeks {FIRST_SCORED_WEEK + 1}-{upcoming_week}")
    print(f"  Sessions           {len(decisions)}")
    print(f"  F1                 {f1_score(would_hit, said_up):.2f}")
    print(f"  Precision          {precision_score(would_hit, said_up):.2f}")
    print(f"  Recall             {recall_score(would_hit, said_up):.2f}")
    print(f"  F1 if always up    {f1_score(would_hit, always_up):.2f}")
    print(
        f"  Said up / down     {said_up.mean():.0%} / {(decisions['direction'] == -1).mean():.0%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ROOT / "data/weekly")
    parser.add_argument("--output", type=Path, default=ROOT / "data/next_week_targets_lr.csv")
    parser.add_argument("--evaluate", action="store_true", help="also print past scores")
    arguments = parser.parse_args()

    # Load the log and build one row per session, plus the week to predict
    log = load_log(arguments.input)
    upcoming_week = len(log.weeks)  # weeks are numbered from 0, so this is the next one
    sessions = add_upcoming_week(summarise_sessions(log), upcoming_week)

    # Work out the chance that a step up works, then turn it into targets
    table = add_chances(add_features(sessions))
    targets = build_targets(log, table)

    # Save everything, and print the columns that matter most
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(arguments.output, index=False)

    columns_to_print = [
        "exercise",
        "last_weight",
        "target_weight",
        "change",
        "chance_step_up_works",
        "chance_needed",
        "reason",
    ]
    print(f"Targets for the week of {targets['week_of'].iloc[0]}\n")
    print(targets[columns_to_print].to_string(index=False))
    print(f"\nSaved to {arguments.output}")

    if arguments.evaluate:
        print_scores(table, upcoming_week)


if __name__ == "__main__":
    main()
