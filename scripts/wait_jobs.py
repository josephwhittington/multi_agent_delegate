"""Wait until any of the given job ids reaches a terminal state, then print their states.

Usage: python scripts/wait_jobs.py job-xxx-1 job-xxx-2  (run in the background; exits on first finish)
"""

import os
import sqlite3
import sys
import time

DB = os.path.expandvars(r"%LOCALAPPDATA%\multi_agent_delegate\multi_agent_delegate.sqlite")
jobs = sys.argv[1:]
deadline = time.time() + 3000
while time.time() < deadline:
    c = sqlite3.connect(DB)
    q = f"select job_id,status,model_id,attempts,error_code from jobs where job_id in ({','.join('?' * len(jobs))})"
    rows = c.execute(q, jobs).fetchall()
    c.close()
    done = [r for r in rows if r[1] not in ("queued", "running")]
    if done:
        for r in rows:
            print(*r)
        sys.exit(0)
    time.sleep(20)
print("timeout")
