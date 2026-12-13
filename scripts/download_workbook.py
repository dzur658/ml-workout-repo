"""Download the workout log from Google Sheets as an Excel workbook.

Usage: uv run --env-file .env scripts/download_workbook.py [--output FILE.xlsx]

Signs in as a Google service account, so it can run unattended. Setup steps are in the README.
"""

import argparse
from io import BytesIO
from pathlib import Path

import openpyxl

from workout_targets.google_api import GoogleSheet, add_google_arguments
from workout_targets.workout_log import ROOT

# Exporting a whole spreadsheet is part of the Drive API. The Sheets API only handles cells.
EXPORT_URL = "https://www.googleapis.com/drive/v3/files/{sheet_id}/export"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"


def save(content: bytes, output: Path) -> int:
    """Replace the workbook in one step, so a failed download never damages the old one."""
    sheet_count = len(openpyxl.load_workbook(BytesIO(content), read_only=True).sheetnames)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    partial.write_bytes(content)
    partial.replace(output)
    return sheet_count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_google_arguments(ap)
    ap.add_argument("--output", type=Path, default=ROOT / "workout-files/AA-Workout-Program.xlsx")
    args = ap.parse_args()

    sheet = GoogleSheet(args.sheet_id, args.key, SCOPE)
    url = EXPORT_URL.format(sheet_id=sheet.id)
    content = sheet.request("GET", url, params={"mimeType": XLSX}).content

    sheet_count = save(content, args.output)
    print(f"Saved {sheet_count} sheets ({len(content) / 1024:.0f} KB) to {args.output}")


if __name__ == "__main__":
    main()
