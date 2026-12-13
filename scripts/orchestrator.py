"""Run the whole weekly job: download, extract, predict, upload. Stops at the first failure.

Usage: uv run --env-file .env scripts/orchestrator.py [--dry-run]
       uv run scripts/orchestrator.py --sheet-id ID --key FILE.json [--dry-run]
"""

import argparse
import subprocess
import sys
from pathlib import Path

from workout_targets.google_api import add_google_arguments

SCRIPTS = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_google_arguments(ap)
    ap.add_argument(
        "--dry-run", action="store_true", help="do everything except write to the Google Sheet"
    )
    args = ap.parse_args()

    if not args.sheet_id:
        ap.error("no sheet ID: pass --sheet-id or set GOOGLE_SHEET_ID")

    google = ["--sheet-id", args.sheet_id, "--key", str(args.key)]
    steps = {
        "download_workbook.py": google,
        "extract_workouts.py": [],
        "predict_targets_lr.py": [],
        "upload_targets.py": google + ["--dry-run"] * args.dry_run,
    }
    for step, options in steps.items():
        print(f"\n=== {step} ===", flush=True)
        result = subprocess.run([sys.executable, str(SCRIPTS / step), *options])
        if result.returncode != 0:
            raise SystemExit(f"\n{step} failed, so the weekly job stopped.")
    print("\nWeekly job finished.")


if __name__ == "__main__":
    main()
