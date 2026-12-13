"""Shared by the download and upload scripts: signing in to Google and calling its APIs."""

import argparse
import os
from pathlib import Path

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.service_account import Credentials
from requests import RequestException, Response

from workout_targets.workout_log import ROOT

TIMEOUT = 120  # seconds


def add_google_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --sheet-id and --key."""
    parser.add_argument(
        "--sheet-id", default=os.environ.get("GOOGLE_SHEET_ID"), help="default: $GOOGLE_SHEET_ID"
    )
    parser.add_argument("--key", type=Path, default=ROOT / "secrets/service-account.json")


class GoogleSheet:
    """One Google Sheet, opened as the service account. Any failure ends the script."""

    def __init__(self, sheet_id: str | None, key: Path, scope: str):
        if not sheet_id:
            raise SystemExit("No sheet ID. Set GOOGLE_SHEET_ID in .env or pass --sheet-id.")
        if not key.is_file():
            raise SystemExit(f"No service account key at {key}. See Setup in the README.")
        self.id = sheet_id
        credentials = Credentials.from_service_account_file(key, scopes=[scope])
        self.email = credentials.service_account_email
        self.session = AuthorizedSession(credentials)

    def request(self, method: str, url: str, **options) -> Response:
        try:
            response = self.session.request(method, url, timeout=TIMEOUT, **options)
        except (GoogleAuthError, RequestException) as error:
            raise SystemExit(f"Could not reach or sign in to Google: {error}") from error

        if response.status_code == 404:
            raise SystemExit(
                f"Google can't find sheet {self.id!r}. Check the ID, and that the sheet is shared "
                f"with {self.email}."
            )
        if not response.ok:  # Google's message says what to fix, e.g. an API is not enabled
            raise SystemExit(
                f"Google returned an error ({response.status_code}): {response.text}\n"
                f"If this is about permission, check the access {self.email} has to the sheet."
            )
        return response
