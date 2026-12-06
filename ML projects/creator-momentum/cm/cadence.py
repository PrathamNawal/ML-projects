"""Collection cadence: decide whether a collector run is due, and trigger one.

GitHub's scheduler dropped about 92% of the collector's hourly cron attempts (see
docs/DECISIONS.md #24), so the cadence is driven by an external cron that calls this module
every 30 minutes. The same "is a run due?" rule is used in two places:

  python -m cm.cadence gate      inside the workflow: writes due=true|false to $GITHUB_OUTPUT
  python -m cm.cadence dispatch  on the external cron: starts the workflow only when due

`dispatch` checks the release itself, so ticks that are not due cost no Actions minutes.
Standard library only, so the external cron needs no `pip install`.

Environment: GITHUB_REPOSITORY (owner/repo), a token in GH_DISPATCH_TOKEN or GITHUB_TOKEN/GH_TOKEN
(fine-grained, this repo only: Actions read/write, Contents read), optional MIN_GAP_HOURS (default 3.75),
CM_DATA_RELEASE_TAG and CM_COLLECT_WORKFLOW.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Iterable

SNAPSHOT_PREFIX = "snapshots-"
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
DEFAULT_MIN_GAP_HOURS = 3.75
DEFAULT_REPO = "PrathamNawal/ML-projects"
DEFAULT_TAG = "creator-momentum-data"
DEFAULT_WORKFLOW = "creator-momentum-collect.yml"
API = "https://api.github.com"


def snapshot_time(name: str) -> datetime | None:
    """Collection start time encoded in a snapshot asset name (the `observed_at` of its rows)."""
    if not name.startswith(SNAPSHOT_PREFIX):
        return None
    try:
        return datetime.strptime(name[len(SNAPSHOT_PREFIX):].split(".")[0], STAMP_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def newest_snapshot(names: Iterable[str]) -> datetime | None:
    times = [t for t in map(snapshot_time, names) if t is not None]
    return max(times) if times else None


def is_due(newest: datetime | None, now: datetime, min_gap_hours: float = DEFAULT_MIN_GAP_HOURS) -> bool:
    """A run is due when there is no snapshot yet or the newest one is at least `min_gap_hours` old.

    The gap is measured from collection *start* (the file stamp), the same clock the
    `collection_gap_p90_hours` metric uses. With ticks every 30 minutes and 3.75 h, runs land 4 h apart
    (queue delays under 15 minutes are absorbed) and a missed tick costs 30 minutes (4.5 h), inside the 5 h target.
    """
    if newest is None:
        return True
    return (now - newest).total_seconds() >= min_gap_hours * 3600


# --- GitHub REST ---------------------------------------------------------------------------------

Fetch = Callable[[str, str, dict | None], dict]


def _token() -> str:
    for key in ("GH_DISPATCH_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(key):
            return os.environ[key]
    raise SystemExit("No GitHub token: set GH_DISPATCH_TOKEN (fine-grained PAT, Actions read/write + Contents read).")


def github(method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "creator-momentum-cadence"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def release_asset_names(repo: str, tag: str, fetch: Fetch = github) -> list[str] | None:
    """All asset names of the data release (paged); None if the release does not exist yet."""
    try:
        release = fetch("GET", f"/repos/{repo}/releases/tags/{tag}", None)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    names: list[str] = []
    page = 1
    while True:
        batch = fetch("GET", f"/repos/{repo}/releases/{release['id']}/assets?per_page=100&page={page}", None)
        names += [a["name"] for a in batch]
        if len(batch) < 100:
            return names
        page += 1


def run_in_flight(repo: str, workflow: str, fetch: Fetch = github) -> bool:
    for status in ("queued", "in_progress"):
        if fetch("GET", f"/repos/{repo}/actions/workflows/{workflow}/runs?status={status}&per_page=1", None).get(
                "total_count", 0):
            return True
    return False


def decide(repo: str, tag: str, now: datetime, min_gap_hours: float, fetch: Fetch = github) -> tuple[bool, str]:
    names = release_asset_names(repo, tag, fetch)
    newest = newest_snapshot(names or [])
    due = is_due(newest, now, min_gap_hours)
    age = "none yet" if newest is None else f"{(now - newest).total_seconds() / 3600:.2f} h old"
    return due, f"newest snapshot {newest.isoformat() if newest else '-'} ({age}); minimum gap {min_gap_hours} h; due={str(due).lower()}"


def dispatch(repo: str, tag: str, workflow: str, ref: str, now: datetime, min_gap_hours: float,
             fetch: Fetch = github) -> str:
    due, why = decide(repo, tag, now, min_gap_hours, fetch)
    if not due:
        return f"skip: {why}"
    if run_in_flight(repo, workflow, fetch):
        return f"skip: a collector run is already queued or running; {why}"
    # force=false: the workflow re-checks the gate, so a duplicate trigger is a cheap no-op.
    fetch("POST", f"/repos/{repo}/actions/workflows/{workflow}/dispatches", {"ref": ref, "inputs": {"force": "false"}})
    return f"dispatched: {why}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["gate", "dispatch"])
    parser.add_argument("--force", default="false", help="gate only: 'true' skips the check (manual runs)")
    args = parser.parse_args(argv)

    repo = os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO)
    tag = os.environ.get("CM_DATA_RELEASE_TAG", DEFAULT_TAG)
    min_gap = float(os.environ.get("MIN_GAP_HOURS", DEFAULT_MIN_GAP_HOURS))
    now = datetime.now(timezone.utc)

    if args.command == "dispatch":
        workflow = os.environ.get("CM_COLLECT_WORKFLOW", DEFAULT_WORKFLOW)
        print(dispatch(repo, tag, workflow, os.environ.get("CM_DISPATCH_REF", "master"), now, min_gap))
        return 0

    if args.force.lower() == "true":
        due, why = True, "forced (manual run)"
    else:
        try:
            due, why = decide(repo, tag, now, min_gap)
        except Exception as exc:  # fail open: a spare run costs less than a missing snapshot
            due, why = True, f"could not read the release ({exc}); collecting anyway"
    print(f"Collection due: {why}")
    for key, line in (("GITHUB_OUTPUT", f"due={str(due).lower()}\n"),
                      ("GITHUB_STEP_SUMMARY", f"Collection due: {str(due).lower()} ({why})\n")):
        if os.environ.get(key):
            with open(os.environ[key], "a") as fh:
                fh.write(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
