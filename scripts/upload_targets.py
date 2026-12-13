"""Add next week's tab to the Google Sheet, with the target weights filled in.

Usage: uv run --env-file .env scripts/upload_targets.py [--dry-run] [--date YYYY-MM-DD]

Copies the Template tab, names the copy after today's date ('12_13_2026') and fills in its
'Weight Used' column from data/next_week_targets_lr.csv. Existing tabs are never changed.
"""

import argparse
import re
from datetime import date, timedelta
from itertools import count
from pathlib import Path

import pandas as pd

from workout_targets.google_api import GoogleSheet, add_google_arguments
from workout_targets.workout_log import NO_WEIGHT, ROOT

API = "https://sheets.googleapis.com/v4/spreadsheets"
SCOPE = "https://www.googleapis.com/auth/spreadsheets"
TEMPLATE = "Template"

# A newer tab than this means the script already ran for this week. Running again would treat the
# new, still empty tab as a finished week.
MIN_DAYS_BETWEEN_TABS = 4


def tab_name(day: date) -> str:
    return f"{day:%m_%d_%Y}"


def is_tab_for(title: str, day: date) -> bool:
    """Whether a tab is named after this day. Older tabs have no year ('12_6')."""
    numbers = [int(part) for part in title.split("_")]
    return numbers == [day.month, day.day, day.year][: len(numbers)]


def read_targets(path: Path) -> tuple[dict[str, float], date]:
    """Return {exercise: target weight}, and the start of the last week the targets learned from."""
    if not path.is_file():
        raise SystemExit(f"No targets at {path}. Run scripts/predict_targets_lr.py first.")
    table = pd.read_csv(path)
    if table.empty or table["target_weight"].isna().any():
        raise SystemExit(f"{path} is empty or has blank target weights.")
    last_logged = date.fromisoformat(table["week_of"].iloc[0]) - timedelta(days=7)
    return dict(zip(table["exercise"], table["target_weight"].astype(float))), last_logged


def check_week(titles: list[str], last_logged: date, today: date) -> None:
    """Stop if the targets are out of date, or this week's tab has already been made."""
    # Tabs are ordered newest first
    dated = (title for title in titles if re.fullmatch(r"\d{1,2}_\d{1,2}(_\d{4})?", title))
    newest = next(dated, None)
    if newest is None or not is_tab_for(newest, last_logged):
        raise SystemExit(
            f"The targets were made from data up to {last_logged}, but the newest tab is "
            f"{newest!r}. Download, extract and predict again. If that doesn't help, look for "
            "leftover CSVs in data/weekly."
        )
    if (today - last_logged).days < MIN_DAYS_BETWEEN_TABS:
        raise SystemExit(
            f"The newest tab, {newest!r}, is too recent to add one for {today}. "
            "This week's tab has probably been made already."
        )
    if tab_name(today) in titles:
        raise SystemExit(f"There is already a tab named {tab_name(today)!r}.")


def match_weights(
    template: list[list], targets: dict[str, float]
) -> tuple[int, dict[int, tuple[str, float | str]]]:
    """Return the 'Weight Used' column, and {row: (exercise, value)}. Both count from 0."""
    header = [str(cell).strip() for cell in template[0]] if template else []
    if not {"Exercise", "Weight Used"} <= set(header):
        raise SystemExit(f"{TEMPLATE!r} needs 'Exercise' and 'Weight Used' columns in row 1.")
    exercise_column = header.index("Exercise")

    # Google leaves empty cells off the end of a row, so a row can be short
    exercises = {
        row: str(cells[exercise_column]).strip()
        for row, cells in enumerate(template)
        if row > 0 and len(cells) > exercise_column and str(cells[exercise_column]).strip()
    }
    if missing := sorted(set(targets) - set(exercises.values())):
        print(
            f"WARNING: skipped, not in {TEMPLATE!r}: {', '.join(missing)}. "
            "If you renamed one, use the same name in the older tabs too."
        )

    if len(missing) == len(targets):
        raise SystemExit(f"None of the exercises with a target are in {TEMPLATE!r}.")

    values = targets | {NO_WEIGHT: "N/A"}
    if new := [name for name in exercises.values() if name not in values]:
        print(f"No target yet, left blank: {', '.join(new)}")
    weights = {row: (name, values[name]) for row, name in exercises.items() if name in values}
    return header.index("Weight Used"), weights


def build_requests(
    tabs: list[dict], name: str, column: int, weights: dict[int, tuple[str, float | str]]
) -> list[dict]:
    """The copy and every weight. Sent together, Google applies all of them or none."""
    template = next(tab for tab in tabs if tab["title"] == TEMPLATE)
    used_ids = {tab["sheetId"] for tab in tabs}
    new_id = next(number for number in count(1) if number not in used_ids)

    copy = {
        "duplicateSheet": {
            "sourceSheetId": template["sheetId"],
            "insertSheetIndex": template["index"] + 1,  # right after Template: newest first
            "newSheetId": new_id,
            "newSheetName": name,
        }
    }
    fills = [
        {
            "updateCells": {
                "start": {"sheetId": new_id, "rowIndex": row, "columnIndex": column},
                "rows": [{"values": [{"userEnteredValue": cell_value(value)}]}],
                "fields": "userEnteredValue",  # keeps the formatting
            }
        }
        for row, (_, value) in weights.items()
    ]
    return [copy, *fills]


def cell_value(value: float | str) -> dict:
    return {"stringValue": value} if isinstance(value, str) else {"numberValue": value}


def get_tabs(sheet: GoogleSheet, url: str, retry: bool = True) -> list[dict]:
    """Every tab's sheetId, title and index, in order."""
    fields = {"fields": "sheets.properties(sheetId,title,index)"}
    response = sheet.request("GET", url, retry=retry, params=fields)
    tabs = [tab["properties"] for tab in response.json()["sheets"]]
    return sorted(tabs, key=lambda tab: tab["index"])


def add_tab(sheet: GoogleSheet, url: str, requests: list[dict]) -> None:
    """Send the new tab to Google.

    If Google adds the tab but its reply is lost, the retry fails because the tab already exists.
    So after a failure, look for the tab: it is all or nothing, so if it is there, it is complete.
    """
    try:
        sheet.request("POST", f"{url}:batchUpdate", json={"requests": requests})
    except SystemExit as failure:
        copy = requests[0]["duplicateSheet"]
        name = copy["newSheetName"]
        try:
            tabs = get_tabs(sheet, url, retry=False)
        except SystemExit:
            raise SystemExit(
                f"Could not confirm whether tab {name!r} was added, so check the sheet. {failure}"
            ) from failure
        if (copy["newSheetId"], name) not in [(tab["sheetId"], tab["title"]) for tab in tabs]:
            raise SystemExit(f"Tab {name!r} was not added. {failure}") from failure


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_google_arguments(ap)
    ap.add_argument("--input", type=Path, default=ROOT / "data/next_week_targets_lr.csv")
    ap.add_argument("--date", type=date.fromisoformat, default=date.today(), help="default: today")
    ap.add_argument("--dry-run", action="store_true", help="show the new tab without adding it")
    args = ap.parse_args()

    targets, last_logged = read_targets(args.input)
    sheet = GoogleSheet(args.sheet_id, args.key, SCOPE)
    url = f"{API}/{sheet.id}"

    # Look at the live sheet, and check that it is safe to add a tab
    tabs = get_tabs(sheet, url)
    titles = [tab["title"] for tab in tabs]
    if TEMPLATE not in titles:
        raise SystemExit(f"The sheet has no {TEMPLATE!r} tab.")
    check_week(titles, last_logged, args.date)

    # Match the targets to the template's rows
    template = sheet.request("GET", f"{url}/values/{TEMPLATE}").json().get("values", [])
    column, weights = match_weights(template, targets)

    name = tab_name(args.date)
    print(f"Tab {name!r}:")
    for exercise, value in weights.values():
        print(f"  {exercise:<32}{value if isinstance(value, str) else f'{value:g}':>6}")

    if args.dry_run:
        print("Dry run: nothing was written.")
        return
    requests = build_requests(tabs, name, column, weights)
    add_tab(sheet, url, requests)
    print(f"Added tab {name!r} with {len(weights)} rows filled in.")


if __name__ == "__main__":
    main()
