"""Wait until any of the given job ids reaches a terminal state, then print their states.

Usage: python scripts/wait_jobs.py [--timeout SECONDS] job-xxx-1 job-xxx-2
Run it in the background; it exits on the first finished job.

Exit codes: 0 a job finished; 2 bad usage, or a job id is not in the table (typo, or a job from
another database), reported at once instead of waiting; 3 timeout (default 3000 s).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time

DB = os.path.expandvars(r"%LOCALAPPDATA%\multi_agent_delegate\multi_agent_delegate.sqlite")
POLL_S = 20
#: submit_task writes the job row before it returns, so an id still missing after this grace is wrong.
MISSING_GRACE_S = 10


def fetch(jobs: list[str]) -> list[tuple[object, ...]]:
    con = sqlite3.connect(DB)
    try:
        q = f"select job_id,status,model_id,attempts,error_code from jobs where job_id in ({','.join('?' * len(jobs))})"
        return con.execute(q, jobs).fetchall()
    finally:
        con.close()


def main(argv: list[str]) -> int:
    timeout = 3000.0
    if argv[:1] == ["--timeout"]:
        if len(argv) < 2:
            print("usage: wait_jobs.py [--timeout SECONDS] JOB_ID...", file=sys.stderr)
            return 2
        timeout, argv = float(argv[1]), argv[2:]
    jobs = list(dict.fromkeys(argv))
    if not jobs:
        print("usage: wait_jobs.py [--timeout SECONDS] JOB_ID...", file=sys.stderr)
        return 2
    if not os.path.isfile(DB):
        print(f"database not found: {DB}", file=sys.stderr)
        return 2

    start = time.time()
    while True:
        rows = fetch(jobs)
        missing = sorted(set(jobs) - {str(r[0]) for r in rows})
        if missing and time.time() - start >= MISSING_GRACE_S:
            print(f"unknown job id(s): {' '.join(missing)}", file=sys.stderr)
            for r in rows:
                print(*r)
            return 2
        if any(r[1] not in ("queued", "running") for r in rows):
            for r in rows:
                print(*r)
            return 0
        if time.time() - start >= timeout:
            print("timeout")
            for r in rows:
                print(*r)
            return 3
        time.sleep(min(POLL_S, MISSING_GRACE_S) if missing else POLL_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
