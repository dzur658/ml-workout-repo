# Workout target predictor

Predicts next week's target weight for each exercise from a workout log kept in Google Sheets.

There are two predictors. Both follow the rep ranges and RIR (reps in reserve) written in the sheet:

- **Logistic regression** (`scripts/predict_targets_lr.py`) is the one to use each week. It predicts the decision directly: would going up one weight step work?
- **XGBoost** (`experimentation/predict_targets.py`) is an earlier experiment, kept for comparison. It predicts reps at each weight and uses rules to pick one.

Logistic regression makes better go-up decisions (see [How well it works](#how-well-it-works)).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer.

```bash
uv sync
uv run pre-commit install   # once per clone: clears notebook outputs before each commit
```

`uv sync` installs everything, including the notebook and XGBoost packages. For only what the weekly run needs, use `uv sync --no-default-groups`, and add the same flag to `uv run`.

### Google Sheets access

The download and upload scripts sign in as a service account: a Google account for scripts, which needs no browser login. Once per project:

1. In the [Google Cloud console](https://console.cloud.google.com/), create or pick a project and enable the **Google Drive API** (for the download) and the **Google Sheets API** (for the upload).
2. Under **IAM & Admin > Service Accounts**, create a service account. It needs no roles.
3. Open it, go to **Keys > Add key > Create new key > JSON**, and save the file as `secrets/service-account.json`.
4. Share the workout sheet with the service account's email address, as an Editor.
5. Run `cp .env.example .env` and fill in the sheet's ID.

The key works like a password. `secrets/`, `.env`, the workbook and everything in `data/` are ignored by git.

To skip all this, export the sheet by hand to `workout-files/AA-Workout-Program.xlsx`, then run only the extract and predict steps below.

## Weekly use

Once the week is logged in the Google Sheet, run:

```bash
uv run --env-file .env scripts/orchestrator.py
```

This adds a tab for the new week, named after today's date, with the target weights filled in. Add `--dry-run` to do everything except write to the Google Sheet. It is meant to run on Sundays at 8:00 UTC, before the first workout of the week.

The sheet ID and key can also be passed directly, with no `.env`:

```bash
uv run scripts/orchestrator.py --sheet-id <ID> --key path/to/service-account.json
```

If Google or your internet connection is down, each call to Google is retried after 1, 2, 5, 20, 60 and 180 minutes, then the job gives up (about 4.5 hours in all). Problems that waiting won't fix, such as a wrong sheet ID or missing access, stop it right away. The waits are `RETRY_WAITS` in `src/workout_targets/google_api.py`.

It runs these steps in order and stops at the first failure. Each also works on its own:

```bash
uv run --env-file .env scripts/download_workbook.py    # Google Sheets -> workout-files/*.xlsx
uv run scripts/extract_workouts.py                     # workbook -> data/weekly/*.csv
uv run scripts/predict_targets_lr.py                   # -> data/next_week_targets_lr.csv
uv run --env-file .env scripts/upload_targets.py       # -> new tab in the Google Sheet
```

The predict step retrains on the full log. Add `--evaluate` to it to also print its F1, precision and recall on past weeks.

The upload only ever adds a tab, and writes nothing if:

- the targets weren't made from the newest tab in the sheet
- the newest tab is less than 4 days old, which means the job already ran this week
- a tab with today's name exists

An exercise with a target that isn't in `Template` is skipped with a warning, so you can drop one from the program. If you rename one, rename it in the older tabs too, or it starts over with no history.

For the XGBoost version, run `uv run experimentation/predict_targets.py`, which saves to `data/next_week_targets.csv`.

## Docker

The image runs the orchestrator with only the packages it needs. It works on 64-bit PCs and on a Raspberry Pi with a **64-bit** OS (`uname -m` says `aarch64`). Build it on the machine that will run it.

With `.env` and `secrets/service-account.json` in place (see [Google Sheets access](#google-sheets-access)):

```bash
docker compose build
docker compose run --rm weekly-job --dry-run    # everything except writing to the sheet
docker compose run --rm weekly-job              # the real thing
```

- Run `docker compose build` again after changing the code.
- The key and `.env` are read when the job runs and are never copied into the image.
- Nothing is kept between runs. Each one starts from a fresh download of the sheet.
- The container runs as user 1000, which must be able to read the key file. That is normally the first user on a Raspberry Pi (check with `id -u`).

## Logging format

- **One sheet per week, newest first.** Copy `Template` and keep its column names.
- **Sheet names are start dates:** `12_13_2026` (MM_DD_YYYY). Older names with no year still work: `12_6` (start date) or `1026-111` (Oct 26 to Nov 1). For those, sheet order settles the year and any name that could be read two ways.
- **`12-5` in a reps cell** means 12 reps, then a drop set or short rest, then 5 more to failure. Excel may store it as a date; the extraction script converts it back.
- **Weight with no reps** counts as not performed.

The oldest sheet's start date is set by `FIRST_WEEK` in `scripts/extract_workouts.py`. Change it if you start a new workbook.

## How a target is chosen

The quantity being predicted is **rep capacity**: reps + RIR. A session **hits** its target when every straight set reaches the low end of the rep range at the low end of the target RIR. For 4-6 reps at 2-3 RIR, that means at least 4 reps with 2 left, or a capacity of 6. Doing 4 reps at 1 RIR is a miss.

### Logistic regression

| Decision | When |
|---|---|
| **Up** one step | The chance that a step up works clears the bar |
| **Down** one step | You missed twice in a row, and a step up doesn't clear the bar |
| **Same** | Otherwise |

The bar is the cut-off that gave the best F1 on past forecasts, and it is retuned every run. Always saying "same" would score an F1 of 0, so tuning for F1 is what keeps it from getting stuck there. How long you have been at a weight is one of the model's inputs.

### XGBoost

| Decision | When |
|---|---|
| **Up** | You hit the target last time, you had enough room to spare (or topped out every set), and the new weight has at least a 70% chance of a hit |
| **Same** | You aren't ready yet, you missed once, or the next jump is too risky |
| **Down** | You missed twice in a row, and the current weight is not likely enough to be a hit next time |

- Increases are capped at 5% or one weight step, whichever is larger.
- Staying the same is penalised more the longer you have been at a weight, but only when you are ready to go up.
- The model is constrained so that a heavier weight can never look easier.

### Both

- Rest-pause and drop sets go to failure, so they aren't judged against the RIR target.
- Hanging leg raises are left out because they have no weight.
- Bodyweight (for pull-ups) and weight steps are set in `src/workout_targets/workout_log.py`. Each predictor's own settings are at the top of its script.

## How well it works

### Deciding when to go up

Weeks 33-72, each forecast from earlier weeks only. Higher is better.

| | F1 | Precision | Recall |
|---|---|---|---|
| Logistic regression | **0.75** | **0.71** | 0.80 |
| XGBoost and rules | 0.64 | 0.65 | 0.64 |
| Always go up | 0.55 | 0.38 | 1.00 |

Most sessions stayed at the same weight, so the log only shows whether a step up would have worked about a quarter of the time. The rest are estimated with the rep-max formula, which has been a bit pessimistic on this log. Trust the ranking more than the exact scores.

### Predicting reps (XGBoost version)

Tested with 5 expanding time-ordered folds, forecasting each week from earlier weeks only. Lower is better.

| | Reps error (MAE), folds 1-4 | Reps error (MAE), fold 5 | Chance-of-hit error (Brier), fold 5 |
|---|---|---|---|
| XGBoost | **0.90** | 0.77 | **0.10** |
| Same as last session | 0.94 | **0.72** | 0.14 |
| Rep-max formula | 1.12 | 0.76 | 0.13 |

On reps alone, XGBoost is close to assuming you'll repeat last session, and it was slightly worse in fold 5, the final check. It is used in that version because its chances of success are more accurate, and because "same as last session" can't compare different weights.

The log can't show what would have happened at weights that were never tried, so this doesn't prove the targets lead to PRs.

## Project layout

| Path | What it is |
|---|---|
| `scripts/orchestrator.py` | Runs the four weekly steps below in order |
| `scripts/download_workbook.py` | Downloads the Google Sheet as an Excel workbook, replacing the old copy |
| `scripts/extract_workouts.py` | Turns the workbook into one clean CSV per week |
| `scripts/predict_targets_lr.py` | Logistic regression predictor |
| `scripts/upload_targets.py` | Adds the new week's tab to the Google Sheet, with target weights filled in |
| `src/workout_targets/workout_log.py` | Shared by both predictors: bodyweight, weight steps and loading the log |
| `src/workout_targets/google_api.py` | Shared by the download and upload: signing in to Google and handling errors |
| `experimentation/predict_targets.py` | XGBoost predictor |
| `experimentation/notebooks/strength_model.ipynb` | Experiments: cross-validation, picker settings and charts for the XGBoost version. Not needed for weekly targets |
| `Dockerfile`, `compose.yaml` | Run the weekly job in a container |
| `workout-files/` | The workbook (ignored by git) |
| `data/` | Generated files (ignored by git) |

The notebook also has a Bayesian strength model in an appendix. It lost to XGBoost and is off by default; rebuilding its fits takes about 90 minutes.
