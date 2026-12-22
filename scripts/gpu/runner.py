"""Serial GPU queue: runs <queue>/pending/*.sh in name order, within a cap on total GPU hours.

A finished job moves to done/ or failed/, its output goes to logs/, its time to ledger.jsonl.
`touch PAUSE` holds the queue after the current job, `touch STOP` ends it.
"""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def say(*text):
    print(time.strftime("%F %T", time.gmtime()), "UTC", *text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue", type=Path)
    p.add_argument("--cap-hours", type=float, required=True)
    p.add_argument("--wait-for", help="do not start while a process matching this runs")
    p.add_argument("--exit-when-empty", action="store_true")
    o = p.parse_args()
    q = o.queue.resolve()
    ledger = q / "ledger.jsonl"
    for name in ("pending", "done", "failed", "logs"):
        (q / name).mkdir(parents=True, exist_ok=True)

    def used():
        lines = ledger.read_text().splitlines() if ledger.exists() else []
        return sum(json.loads(line)["seconds"] for line in lines)

    def busy():
        found = o.wait_for and subprocess.run(["pgrep", "-f", o.wait_for], capture_output=True)
        return bool(found) and len(found.stdout.split()) > 1  # one match is this process

    say("queue up, used hours", round(used() / 3600, 2), "of", o.cap_hours)
    while not (q / "STOP").exists():
        jobs = sorted((q / "pending").glob("*.sh"))
        if not jobs and o.exit_when_empty:
            break
        if not jobs or (q / "PAUSE").exists() or busy():
            time.sleep(2)
            continue
        left = o.cap_hours * 3600 - used()
        if left <= 0:
            say("GPU cap reached")
            break
        job, start = jobs[0], time.time()
        say("start", job.name)
        with (q / "logs" / f"{job.stem}.log").open("a") as log:
            run = subprocess.Popen(
                ["bash", str(job)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = run.wait(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(run.pid, signal.SIGTERM)
                code = "cap"
        seconds = round(time.time() - start, 1)
        with ledger.open("a") as f:
            f.write(json.dumps(dict(job=job.name, rc=code, seconds=seconds)) + "\n")
        job.rename(q / ("done" if code == 0 else "failed") / job.name)
        say("end", job.name, "rc", code, "minutes", round(seconds / 60, 1))


if __name__ == "__main__":
    main()
