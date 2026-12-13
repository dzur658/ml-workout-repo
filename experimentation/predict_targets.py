"""Predict next week's target weight for every exercise with XGBoost.

An earlier experiment, kept for comparison. Use scripts/predict_targets_lr.py for weekly targets.

Usage:
    uv run scripts/extract_workouts.py           # workbook -> data/weekly/*.csv
    uv run experimentation/predict_targets.py    # -> data/next_week_targets.csv

How it works:
    1. XGBoost predicts rep capacity (reps + RIR) for a set at any weight.
    2. Its past forecasting errors turn that into a chance of hitting the target. A target is hit
       when every straight set reaches the low end of its rep range at the target RIR.
    3. The picker chooses a weight from those chances, with a limited penalty for staying the same.

Loading, bodyweight and weight steps are in src/workout_targets/workout_log.py.

experimentation/notebooks/strength_model.ipynb imports this file to evaluate and experiment with the same code.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from workout_targets.workout_log import (
    BODYWEIGHT,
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

# Weight picker
PICK = {
    "progress": 0.10,  # reward per step up
    "same": 0.30,  # biggest penalty for staying the same (reached after 12 sessions)
    "min_p": 0.70,  # lowest acceptable chance of hitting the target
    "cap": 0.05,  # biggest increase: 5% or one step, whichever is larger
    "ready_q": 0.25,  # readiness bar: this quantile of the room before past successful increases
}

# XGBoost
SEED = 7
CORES = 4
DEVICE = "cpu"  # "cuda" works, but was about 5x slower on a log this size
FIRST_FORECAST = 12  # weeks of history needed before the first walk-forward forecast

FEATURES = [
    "set_no",
    "prev_cap",
    "prev_mean",
    "Rep-max formula",
    "epley_3",
    "change",
    "held",
    "gap",
    "target_reps_low",
    "target_reps_high",
]

# Heavier can never look easier: all weight-dependent features are constrained in one direction.
MONOTONE = {"change": -1, "Rep-max formula": 1, "epley_3": 1}


# ---------------------------------------------------------------------------
# Features and model
# ---------------------------------------------------------------------------


def make_table(sets: pd.DataFrame) -> pd.DataFrame:
    """One row per straight set, with everything known before that session."""
    straight = sets[~sets["is_mini"]].copy()

    # Summarise each session, then look back one session (shift) within each exercise
    ses = (
        straight.groupby(["ex", "week"])
        .agg(load=("load", "first"), cap=("capacity", "mean"))
        .reset_index()
    )
    ses["e1rm"] = ses["load"] * (1 + ses["cap"] / 30)

    by_ex = ses.groupby("ex")
    ses["prev_week"] = by_ex["week"].shift(1)
    ses["prev_load"] = by_ex["load"].shift(1)
    ses["prev_mean"] = by_ex["cap"].shift(1)
    ses["e1rm_3"] = by_ex["e1rm"].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())

    # Sessions in a row at the previous weight
    block = by_ex["load"].transform(lambda x: (x != x.shift(1)).cumsum()).rename("block")
    held = ses.groupby(["ex", block]).cumcount() + 1
    ses["held"] = held.groupby(ses["ex"]).shift(1)

    # Capacity on the same set number last time (or last session's average if there wasn't one)
    prev_set = straight[["ex", "week", "set_no", "capacity"]].rename(
        columns={"week": "prev_week", "capacity": "prev_cap"}
    )
    table = straight.merge(ses.drop(columns=["load", "cap", "e1rm"]), on=["ex", "week"])
    table = table.dropna(subset=["prev_week"])
    table = table.merge(prev_set, on=["ex", "prev_week", "set_no"], how="left")
    table["prev_cap"] = table["prev_cap"].fillna(table["prev_mean"])
    table["gap"] = table["week"] - table["prev_week"]
    assert (table["prev_week"] < table["week"]).all()

    table = at_load(table, table["load"])
    return table.sort_values(["week", "ex", "set_no"]).reset_index(drop=True)


def at_load(table: pd.DataFrame, load) -> pd.DataFrame:
    """The same sets at a different weight: only the weight-dependent features move."""
    out = table.copy()
    out["load"] = load
    out["change"] = out["load"] / out["prev_load"] - 1
    formula = rep_max_reps(out["prev_load"], out["prev_cap"], out["load"])
    out["Rep-max formula"] = formula.clip(lower=0)
    out["epley_3"] = 30 * (out["e1rm_3"] / out["load"] - 1)
    return out


def fit_model(table: pd.DataFrame) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=10,
        subsample=0.8,
        monotone_constraints=MONOTONE,
        random_state=SEED,
        n_jobs=CORES,
        device=DEVICE,
    )
    return model.fit(table[FEATURES], table["capacity"])


def add_forecasts(table: pd.DataFrame) -> pd.DataFrame:
    """Add an `XGBoost` column: each week forecast by a model trained only on earlier weeks.

    The gap between these forecasts and reality is what the chances of success are built from.
    """
    table = table.copy()
    table["XGBoost"] = np.nan
    for week in range(FIRST_FORECAST, int(table["week"].max()) + 1):
        now = table["week"] == week
        if now.any():
            model = fit_model(table[table["week"] < week])
            table.loc[now, "XGBoost"] = model.predict(table.loc[now, FEATURES])
    return table


# ---------------------------------------------------------------------------
# Weight picker
# ---------------------------------------------------------------------------


def summarise_sessions(table: pd.DataFrame) -> pd.DataFrame:
    """One row per past session: was it a hit, and how much room was there the time before?"""
    need = table["target_reps_low"] + table["target_rir_low"]
    ses = (
        table.assign(need=need)
        .groupby(["ex", "week"])
        .agg(
            need=("need", "first"),
            worst=("capacity", "min"),
            pred_worst=("XGBoost", "min"),
            prev_mean=("prev_mean", "first"),
            change=("change", "first"),
        )
        .reset_index()
    )
    ses["hit"] = ses["worst"] >= ses["need"]
    ses["room_before"] = ses["prev_mean"] / ses["need"] - 1
    return ses


def plan_rows(log: Log, week: int) -> pd.DataFrame:
    """Feature rows for `week`, built only from earlier sessions: one per planned straight set."""
    past = log.sets[log.sets["week"] < week]
    last = past.sort_values("week").groupby("ex").tail(1)

    rows = []
    for r in last.to_dict("records"):
        # A final rest-pause or drop set goes to failure, so it isn't judged against target RIR
        n_sets = int(r["target_sets"]) - (r["exercise"] in log.final_set_to_failure)
        for n in range(1, n_sets + 1):
            # capacity is a placeholder: features only ever look at earlier sessions
            rows.append(r | {"week": week, "set_no": n, "is_mini": False, "capacity": 0.0})

    table = make_table(pd.concat([past, pd.DataFrame(rows)], ignore_index=True))
    return table[table["week"] == week]


def pick_weights(
    log: Log,
    table: pd.DataFrame,
    week: int,
    cfg: dict = PICK,
) -> pd.DataFrame:
    """Choose a weight for every exercise in `week`, using only sessions before it.

    `table` must come from add_forecasts(make_table(log.sets)).
    """
    past = table[table["week"] < week]
    model = fit_model(past)
    ses = summarise_sessions(past)

    # How far off past forecasts were for the weakest set of a session
    errors = (ses["worst"] - ses["pred_worst"]).dropna().to_numpy()

    # How much room you usually had before an increase that worked
    good_increases = ses[(ses["change"] > 1e-9) & ses["hit"]]
    ready_at = good_increases["room_before"].quantile(cfg["ready_q"])

    picks = []
    for ex, plan in plan_rows(log, week).groupby("ex"):
        name = log.exercises[ex]
        first = plan.iloc[0]
        step = step_size(name)
        last_load = first["prev_load"]
        held = int(first["held"])
        need = first["target_reps_low"] + first["target_rir_low"]
        top = first["target_reps_high"] + first["target_rir_low"]

        # 1. Readiness: no miss last time, and either enough room or every set at the top of the
        #    range. (Narrow ranges such as 8-10 can't show enough room without passing the top.)
        mine = ses[ses["ex"] == ex].sort_values("week")
        misses = count_recent_misses(mine["hit"])
        topped = len(mine) > 0 and mine["worst"].iloc[-1] >= top
        room = first["prev_mean"] / need - 1
        ready = misses == 0 and (room >= ready_at or topped)

        # 2. Chance of hitting the target at each candidate: one step down up to the cap
        max_steps = max(1, int(cfg["cap"] * last_load // step))
        chance, capacity = {}, {}
        for n in range(-1, max_steps + 1):
            capacity[n] = model.predict(at_load(plan, last_load + n * step)[FEATURES])
            chance[n] = np.mean(np.round(capacity[n].min() + errors) >= need)
        can_go_up = ready and chance[1] >= cfg["min_p"]

        # 3. Score the candidates that are allowed, and take the best
        score = {}
        for n, p in chance.items():
            not_ready = n > 0 and not ready
            no_reason_to_drop = n < 0 and misses < 2
            if p < cfg["min_p"] or not_ready or no_reason_to_drop:
                continue
            stuck = cfg["same"] * min(held, 12) / 12 if n == 0 and can_go_up else 0.0
            score[n] = cfg["progress"] * n - (1 - p) - stuck

        # If nothing is likely enough: repeat the weight, or drop a step after two misses in a row
        if score:
            best = max(score, key=score.get)
        else:
            best = -1 if misses == 2 else 0

        bodyweight = BODYWEIGHT if name == PULL_UPS else 0.0
        picks.append(
            {
                "week": week,
                "ex": ex,
                "exercise": name,
                "last": last_load - bodyweight,
                "target": last_load - bodyweight + best * step,
                "steps": best,
                "pct": 100 * best * step / last_load,
                "p": chance[best],
                "held": held,
                "reps_low": int(first["target_reps_low"]),
                "reps_high": int(first["target_reps_high"]),
                "rir": int(first["target_rir_low"]),
                "capacity": capacity[best],
                "why": explain(best, misses, ready, topped, can_go_up, held),
            }
        )
    return pd.DataFrame(picks)


def explain(steps, misses, ready, topped, can_go_up, held) -> str:
    if steps > 0:
        reason = "topped out every set" if topped else "room to spare"
        return f"{reason} last time; {held} sessions at this weight"
    if steps < 0:
        return "missed the target twice in a row"
    if misses:
        return "missed the target last time; repeat it"
    if not ready:
        return "build more reps or RIR first"
    if not can_go_up:
        return "next jump is too likely to miss"
    return "recent increase; settle in"


# ---------------------------------------------------------------------------
# Next week's targets
# ---------------------------------------------------------------------------


def next_week_targets(log: Log, table: pd.DataFrame, cfg: dict = PICK) -> pd.DataFrame:
    """Targets for the week after the last one logged."""
    picks = pick_weights(log, table, len(log.weeks), cfg)

    # Average past over-prediction, removed from the reps shown
    bias = (table["XGBoost"] - table["capacity"]).mean()

    def expected_reps(r) -> str:
        reps = np.clip(np.round(r["capacity"] - bias - r["rir"]), 1, r["reps_high"]).astype(int)
        extra = " + final set to failure" if r["exercise"] in log.final_set_to_failure else ""
        return ", ".join(map(str, reps)) + extra

    return pd.DataFrame(
        {
            "week_of": (pd.Timestamp(log.weeks[-1]) + pd.Timedelta(days=7)).date(),
            "exercise": picks["exercise"],
            "last_weight": picks["last"],
            "target_weight": picks["target"],
            "change": picks["target"] - picks["last"],
            "rep_range": picks["reps_low"].astype(str) + "-" + picks["reps_high"].astype(str),
            "target_rir": picks["rir"],
            "expected_reps": picks.apply(expected_reps, axis=1),
            "chance_of_success": picks["p"].round(2),
            "sessions_at_last_weight": picks["held"],
            "reason": picks["why"],
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=ROOT / "data/weekly")
    ap.add_argument("--output", type=Path, default=ROOT / "data/next_week_targets.csv")
    args = ap.parse_args()

    log = load_log(args.input)
    table = add_forecasts(make_table(log.sets))
    targets = next_week_targets(log, table)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(args.output, index=False)

    shown = ["exercise", "last_weight", "target_weight", "change", "chance_of_success", "reason"]
    print(f"Targets for the week of {targets['week_of'].iloc[0]}\n")
    print(targets[shown].to_string(index=False))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
