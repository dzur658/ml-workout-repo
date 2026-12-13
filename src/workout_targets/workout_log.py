"""Shared by the predictors: settings about you and your gym, and loading the workout log."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]  # the project folder

BODYWEIGHT = 185.0  # lb, added to the pull-up weight
PULL_UPS = "Weighted Pull-Ups"
NO_WEIGHT = "Hanging Leg Raise"  # left out: it has no weight to predict

# Smallest weight jumps, in lb
FREE_STEP = 5.0
MACHINE_STEP = 10.0
STEP_OVERRIDES: dict[str, float] = {}  # e.g. {"Incline Dumbbell Press": 10.0}
MACHINES = {
    "Leg Press",
    "Standing Calf Raise",
    "Lat Pulldown (Wide Grip)",
    "Seated Cable Row",
    "Cable Tricep Pushdown",
    "Lying Leg Curl",
    "Glute Kickback (Cable)",
    "Seated Calf Raise",
    "Cable Crunches",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class Log:
    """The workout log in the shapes the models need."""

    raw: pd.DataFrame  # one row per exercise per week, as extracted
    lifts: pd.DataFrame  # the same, weighted and performed exercises only
    sets: pd.DataFrame  # one row per set, with rep capacity
    exercises: list[str]  # position in this list is the `ex` id
    weeks: np.ndarray  # start date of each week; position is the `week` id
    final_set_to_failure: set[str]  # exercises whose last set is a rest-pause or drop set


def load_log(folder: Path = ROOT / "data/weekly") -> Log:
    """Read the weekly CSVs written by extract_workouts.py."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSVs in {folder}. Run scripts/extract_workouts.py first.")

    # Stack the weekly CSVs and number the weeks from 0
    raw = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    raw["week_start"] = pd.to_datetime(raw["week_start"])
    weeks = np.sort(raw["week_start"].unique())
    raw["week"] = np.searchsorted(weeks, raw["week_start"])

    # Keep weighted exercises that were actually done, and number the exercises from 0
    performed = raw["performed"] & raw["weight"].notna() & (raw["exercise"] != NO_WEIGHT)
    lifts = raw[performed].copy()
    exercises = list(dict.fromkeys(lifts["exercise"]))
    lifts["ex"] = lifts["exercise"].map({name: i for i, name in enumerate(exercises)})

    # Pull-ups lift your body as well as the added weight
    lifts["load"] = lifts["weight"] + BODYWEIGHT * (lifts["exercise"] == PULL_UPS)

    # Catch typos in the settings above
    unknown = (MACHINES | set(STEP_OVERRIDES)) - set(exercises)
    if unknown:
        raise SystemExit(f"Settings name exercises that are not in the log: {sorted(unknown)}")

    to_failure = raw.loc[raw["technique"].str.contains("Final set", na=False), "exercise"]
    return Log(raw, lifts, make_sets(lifts), exercises, weeks, set(to_failure))


def make_sets(lifts: pd.DataFrame) -> pd.DataFrame:
    """Reshape to one row per set.

    A set logged '12-5' is 12 reps plus a mini-set to failure. It has no usable RIR for the 12,
    so its capacity is left blank and it is not used to train or score the model.
    """
    keep = [
        "week",
        "week_start",
        "ex",
        "exercise",
        "weight",
        "load",
        "target_sets",
        "target_reps_low",
        "target_reps_high",
        "target_rir_low",
    ]
    # One table per set number, stacked on top of each other
    parts = [
        lifts[keep].assign(
            set_no=number,
            reps=lifts[f"set_{number}_reps"],
            mini=lifts[f"set_{number}_mini_reps"],
            rir=lifts[f"set_{number}_rir"],
        )
        for number in range(1, 5)
    ]
    sets = pd.concat(parts).dropna(subset=["reps"]).sort_values(["ex", "week", "set_no"])

    # Straight sets need an RIR to have a capacity
    sets["is_mini"] = sets["mini"].notna()
    sets = sets[sets["is_mini"] | sets["rir"].notna()].reset_index(drop=True)
    sets["capacity"] = np.where(sets["is_mini"], np.nan, sets["reps"] + sets["rir"])
    return sets


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def step_size(exercise: str) -> float:
    """Smallest weight jump for an exercise, in lb."""
    default = MACHINE_STEP if exercise in MACHINES else FREE_STEP
    return STEP_OVERRIDES.get(exercise, default)


def rep_max_reps(load, reps, new_load):
    """Epley formula: reps possible at new_load, given `reps` possible at `load`."""
    return 30 * (load * (1 + reps / 30) / new_load - 1)


def count_recent_misses(hits: pd.Series) -> int:
    """Misses in a row up to the last session, counting at most 2."""
    recent = hits.tail(2).tolist()
    if not recent or recent[-1]:
        return 0
    return 2 if len(recent) == 2 and not recent[0] else 1
