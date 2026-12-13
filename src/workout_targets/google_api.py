"""Shared by the download and upload scripts: signing in to Google and calling its APIs."""

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

from google.auth.exceptions import GoogleAuthError, RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession
from google.oauth2.service_account import Credentials
from requests import RequestException, Response

from workout_targets.workout_log import ROOT

TIMEOUT = 120  # seconds
RETRY_WAITS = [1, 2, 5, 20, 60, 180]  # minutes before each retry, then give up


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

    def request(self, method: str, url: str, retry: bool = True, **options) -> Response:
        """Call Google. Temporary problems are retried; anything else ends the script at once."""
        for wait in [*RETRY_WAITS, None] if retry else [None]:
            try:
                response = self.session.request(method, url, timeout=TIMEOUT, **options)
            except (GoogleAuthError, RequestException) as error:
                problem = f"Could not reach or sign in to Google: {error}"
                temporary = is_temporary_error(error)
            else:
                if response.ok:
                    return response
                problem = self.explain(response)
                temporary = is_temporary_response(response)

            if not temporary or wait is None:
                raise SystemExit(problem)
            # flush, so the log is up to date during a long wait
            print(f"{datetime.now():%H:%M} {problem}\nTrying again in {wait} min.", flush=True)
            time.sleep(wait * 60)

    def explain(self, response: Response) -> str:
        if response.status_code == 404:
            return (
                f"Google can't find sheet {self.id!r}. Check the ID, and that the sheet is shared "
                f"with {self.email}."
            )
        # Google's message says what to fix, e.g. an API is not enabled
        problem = f"Google returned an error ({response.status_code}): {response.text}"
        if response.status_code == 403:
            problem += f"\nIf this is about permission, check {self.email}'s access to the sheet."
        return problem


def is_temporary_error(error: Exception) -> bool:
    """Whether a call that got no answer, or a failed sign-in, is worth retrying."""
    if isinstance(error, RefreshError):
        # A rejected key comes back as structured details. An outage can be a plain error page.
        rejected = isinstance(error.args[-1], dict)
        return error.retryable or not rejected
    return isinstance(error, (TransportError, RequestException))  # network trouble


def is_temporary_response(response: Response) -> bool:
    """Whether an error is an outage or a rate limit, rather than something to fix."""
    # Drive reports some rate limits as 403, which otherwise means no permission
    rate_limited = response.status_code == 403 and "ratelimitexceeded" in response.text.lower()
    return response.status_code in (408, 429) or response.status_code >= 500 or rate_limited
