"""Download the workout log from Google Sheets as an Excel workbook.

Usage: uv run --env-file .env scripts/download_workbook.py [--output FILE.xlsx]

Signs in as a Google service account, so it can run unattended. Setup steps are in the README.
"""

import argparse
import os
from io import BytesIO
from pathlib import Path

import openpyxl
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.service_account import Credentials
from requests import RequestException

from workout_targets.workout_log import ROOT

# Exporting a whole spreadsheet is part of the Drive API. The Sheets API only handles cells.
EXPORT_URL = "https://www.googleapis.com/drive/v3/files/{sheet_id}/export"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
TIMEOUT = 120  # seconds


def download(sheet_id: str, key: Path) -> bytes:
    """Export the Google Sheet and return the contents of the .xlsx file."""
    credentials = Credentials.from_service_account_file(key, scopes=SCOPES)
    with AuthorizedSession(credentials) as session:
        response = session.get(
            EXPORT_URL.format(sheet_id=sheet_id), params={"mimeType": XLSX}, timeout=TIMEOUT
        )
    if response.status_code == 404:
        raise SystemExit(
            f"Google can't find sheet {sheet_id!r}. Check the ID, and that the sheet is shared "
            f"with {credentials.service_account_email}."
        )
    if not response.ok:  # Google's message says what to fix, e.g. the Drive API is not enabled
        raise SystemExit(f"Google returned an error ({response.status_code}): {response.text}")
    return response.content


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
    ap.add_argument(
        "--sheet-id", default=os.environ.get("GOOGLE_SHEET_ID"), help="default: $GOOGLE_SHEET_ID"
    )
    ap.add_argument("--key", type=Path, default=ROOT / "secrets/service-account.json")
    ap.add_argument("--output", type=Path, default=ROOT / "workout-files/AA-Workout-Program.xlsx")
    args = ap.parse_args()

    if not args.sheet_id:
        raise SystemExit("No sheet ID. Set GOOGLE_SHEET_ID in .env or pass --sheet-id.")
    if not args.key.is_file():
        raise SystemExit(f"No service account key at {args.key}. See Setup in the README.")

    try:
        content = download(args.sheet_id, args.key)
    except (GoogleAuthError, RequestException) as error:
        raise SystemExit(f"Could not reach or sign in to Google: {error}") from error

    sheet_count = save(content, args.output)
    print(f"Saved {sheet_count} sheets ({len(content) / 1024:.0f} KB) to {args.output}")


if __name__ == "__main__":
    main()
