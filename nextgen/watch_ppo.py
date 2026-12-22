"""Run nextgen.ppo_suite with bounded retries and a progress timeout."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: python -m nextgen.watch_ppo INITIAL OUT [suite arguments]")
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.parent / (out.name + ".watchdog")
    def record(event, **details):
        with Path(str(base)+".jsonl").open("a", encoding="utf8") as stream:
            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            print(json.dumps(dict(event=event,time=now,**details)),file=stream)
    with Path(str(base)+".log").open("a", encoding="utf8") as log:
        for attempt in range(3):
            child = subprocess.Popen([sys.executable,"-m","nextgen.ppo_suite",*sys.argv[1:]],
                                     stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            record("started",pid=child.pid,attempt=attempt)
            last = time.monotonic()
            stamp = None
            try:
                while child.poll() is None:
                    artifacts = [out/"state.json",out/"baseline.json",out/"heartbeat.json"]
                    current = max((f.stat().st_mtime_ns for f in artifacts if f.exists()),default=0)
                    if current != stamp:
                        stamp,last = current,time.monotonic()
                    idle = int(time.monotonic()-last)
                    record("alive",pid=child.pid,idle_seconds=idle)
                    if idle > 900:
                        record("stalled",pid=child.pid)
                        raise SystemExit("no progress for 15 minutes, inspect log before resuming")
                    time.sleep(20)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
            if child.returncode == 0:
                record("completed")
                return
            record("failed",code=child.returncode)
            time.sleep(5)
    raise SystemExit("PPO failed three times, inspect watchdog log")


if __name__ == "__main__":
    main()
