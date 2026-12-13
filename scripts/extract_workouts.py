"""Extract each weekly sheet of the workout workbook into one clean CSV.

Usage: uv run scripts/extract_workouts.py [--input FILE.xlsx] [--output DIR]
"""

import argparse
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIRST_WEEK = date(2025, 7, 13)  # start of the oldest sheet; supplies the year
REQUIRED = {"Exercise", "Target Reps", "Target RIR", "Weight Used", "Set 1 Reps"}
NOT_WEEKS = {"Template", "Stretching"}
SETS = range(1, 5)


def month_days(digits: str) -> list[tuple[int, int]]:
    """Every valid (month, day) reading of run-together digits: '112' -> 1/12, 11/2."""
    found = []
    for i in (1, 2):
        month, day = digits[:i], digits[i:]
        if not day or day.startswith("0"):
            continue
        try:
            date(2024, int(month), int(day))  # leap year, so 2/29 is allowed
        except ValueError:
            continue
        found.append((int(month), int(day)))
    return found


def on_or_after(month: int, day: int, floor: date) -> date:
    """First occurrence of month/day on or after floor."""
    for year in range(floor.year, floor.year + 9):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate >= floor:
            return candidate
    raise ValueError(f"No date for {month}/{day} after {floor}")


def week_start(title: str, previous: date | None) -> date:
    """Read a sheet name as a date.

    '12_13_2026' is a full start date, and needs no guessing. Older sheets have no year:
    '12_6' is a start date. '112-118' is start-end, and both ends must make a
    plausible week (3-10 days), which settles most run-together dates. Anything
    still open goes to the reading closest to a week after the previous sheet.
    """
    name = title.replace(" ", "")
    floor = previous + timedelta(days=1) if previous else FIRST_WEEK

    # for sheets that follow the MM_DD_YYYY schema
    if m := re.fullmatch(r"(\d{1,2})_(\d{1,2})_(\d{4})", name):
        start = date(int(m[3]), int(m[1]), int(m[2]))
        if start < floor:
            raise ValueError(f"{title!r} is out of order: it should start on or after {floor}")
        return start

    # for sheets that follow the MM_DD schema
    if m := re.fullmatch(r"(\d{1,2})_(\d{1,2})", name):
        starts = [on_or_after(int(m[1]), int(m[2]), floor)]

    # for sheets that follow the MMDD-MMDD schema
    elif m := re.fullmatch(r"(\d+)-(\d+)", name):
        starts = [on_or_after(*md, floor) for md in month_days(m[1])]
        paired = [
            s
            for s in starts
            if any(3 <= (on_or_after(*e, s) - s).days <= 10 for e in month_days(m[2]))
        ]
        starts = paired or starts  # e.g. '1221-121227' has a typo in its end date
    else:
        raise ValueError(f"Cannot read sheet name {title!r} as a date")
    if not starts:
        raise ValueError(f"No valid date in sheet name {title!r}")
    expected = previous + timedelta(days=7) if previous else FIRST_WEEK
    best = min(starts, key=lambda s: abs((s - expected).days))
    if abs((best - expected).days) > 60:
        raise ValueError(f"{title!r} reads as {best}, far from expected {expected}")
    return best


def parse_reps(value, where: str) -> tuple[int | None, int | None]:
    """Return (main reps, mini-set reps). '12-5' means 12 reps, then 5 more.

    Excel stores many of those entries as dates (12-5 -> December 5).
    """
    if value is None or (isinstance(value, str) and value.strip() in {"", "-"}):
        return None, None
    if isinstance(value, (datetime, date)):
        return value.month, value.day
    if isinstance(value, (int, float)) and float(value).is_integer():
        return int(value), None
    if m := re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", str(value)):
        return int(m[1]), int(m[2]) if m[2] else None
    raise ValueError(f"Unreadable reps {value!r} at {where}")


def parse_number(value, where: str) -> float | None:
    if value is None or str(value).strip().lower() in {"", "-", "n/a", "na"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Unreadable number {value!r} at {where}") from None


def parse_range(value) -> tuple[int | None, int | None]:
    """'8-12' -> (8, 12); '0' -> (0, 0); 'To Failure' -> (None, None)."""
    if isinstance(value, (datetime, date)):
        return value.month, value.day
    if isinstance(value, float):
        value = int(value)
    m = re.match(r"\s*(\d+)(?:\s*-\s*(\d+))?", str(value))
    return (int(m[1]), int(m[2] or m[1])) if m else (None, None)


def mini_type(technique: str) -> str:
    text = technique.lower()
    if "rest-pause" in text:
        return "rest_pause"
    return "drop_set" if "drop set" in text else "unknown"


def read_sheet(ws, start: date) -> pd.DataFrame:
    header = {str(c.value).strip(): i for i, c in enumerate(ws[1]) if c.value is not None}
    rows = []
    for n, cells in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if not cells[header["Exercise"]]:
            continue

        def get(col):
            return cells[header[col]]

        where = f"{ws.title!r} row {n}"
        rep_low, rep_high = parse_range(get("Target Reps"))
        rir_low, rir_high = parse_range(get("Target RIR"))
        technique = str(get("Technique Focus") or "")
        row = {
            "week_start": start.isoformat(),
            "source_sheet": ws.title,
            "day": int(cells[0]),
            "workout": get("Workout Name"),
            "exercise": str(get("Exercise")).strip(),
            "target_sets": int(get("Target Sets")),
            "target_reps_low": rep_low,
            "target_reps_high": rep_high,
            "target_rir_low": rir_low,
            "target_rir_high": rir_high,
            "target_rest_s": int(get("Target Rest (s)")),
            "technique": technique,
            "weight": parse_number(get("Weight Used"), where),
        }
        for s in SETS:
            main, mini = parse_reps(get(f"Set {s} Reps"), where)
            row[f"set_{s}_reps"], row[f"set_{s}_mini_reps"] = main, mini
            row[f"set_{s}_rir"] = parse_number(get(f"Set {s} RIR"), where)
        has_mini = any(row[f"set_{s}_mini_reps"] is not None for s in SETS)
        row["mini_type"] = mini_type(technique) if has_mini else None
        row["performed"] = any(row[f"set_{s}_reps"] is not None for s in SETS)
        row["flags"] = ";".join(
            f"set_{s}_rir_high" for s in SETS if (row[f"set_{s}_rir"] or 0) >= 6
        )
        row["notes"] = get("Notes")
        rows.append(row)
    return pd.DataFrame(rows)


def flag_weight_blips(weeks: list[pd.DataFrame]) -> None:
    """Flag one-week drops of 10%+ that rebound the next session. Values are kept."""
    log = pd.concat(weeks, keys=range(len(weeks)))
    log = log[log["performed"] & log["weight"].notna()]
    for _, g in log.groupby("exercise"):
        before, after = g["weight"].shift(1), g["weight"].shift(-1)
        blip = (g["weight"] <= 0.9 * before) & (g["weight"] <= 0.9 * after)
        for week, row in g.index[blip]:
            old = weeks[week].loc[row, "flags"]
            weeks[week].loc[row, "flags"] = ";".join(filter(None, [old, "weight_blip"]))


def extract(path: Path) -> list[pd.DataFrame]:
    wb = openpyxl.load_workbook(path, data_only=True)
    sheets = [
        ws
        for ws in wb.worksheets
        if ws.title not in NOT_WEEKS and REQUIRED <= {c.value for c in ws[1]}
    ]
    if not sheets:
        raise ValueError("No weekly workout sheets found")
    weeks, previous = [], None
    for ws in reversed(sheets):  # the workbook is ordered newest first
        previous = week_start(ws.title, previous)
        week = read_sheet(ws, previous)
        if week.empty or week["exercise"].duplicated().any():
            raise ValueError(f"Sheet {ws.title!r} is empty or repeats an exercise")
        weeks.append(week)
    flag_weight_blips(weeks)
    return weeks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=ROOT / "workout-files/AA-Workout-Program.xlsx")
    ap.add_argument("--output", type=Path, default=ROOT / "data/weekly")
    args = ap.parse_args()

    weeks = extract(args.input)  # everything parses before anything is written
    args.output.mkdir(parents=True, exist_ok=True)
    whole = [c for c in weeks[0] if c.endswith("_reps") or c.startswith("target_")]
    names = set()
    for week in weeks:
        name = f"{week['week_start'].iloc[0]}.csv"
        names.add(name)
        week.astype({c: "Int64" for c in whole}).to_csv(args.output / name, index=False)

    log = pd.concat(weeks)
    minis = int(log[[f"set_{s}_mini_reps" for s in SETS]].notna().sum().sum())
    print(f"Wrote {len(weeks)} weekly CSVs ({len(log)} rows) to {args.output}")
    print(f"Weeks: {log['week_start'].min()} to {log['week_start'].max()}")
    print(f"Rows per week: {sorted({len(w) for w in weeks})}")
    print(
        f"Mini-sets: {minis}   Not performed: {int((~log['performed']).sum())}   "
        f"Flagged rows: {int((log['flags'] != '').sum())}"
    )
    if stale := sorted(p.name for p in args.output.glob("*.csv") if p.name not in names):
        print(f"WARNING: CSVs not from this workbook: {', '.join(stale)}")


if __name__ == "__main__":
    main()
