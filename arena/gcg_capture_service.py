"""Build, run, and consume the headless GCG capture sidecar.

The process needs pktmon access and must be started before the game logs in.
Decoded messages and status stay under runs/gcg-service unless overridden.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .gcg_service import serve

ROOT = Path(__file__).resolve().parent.parent
SIDECAR = ROOT / "capture-sidecar"
EXE = SIDECAR / "target" / "release" / "gcg-capture-service.exe"
DEFAULT_OUTPUT = ROOT / "runs" / "gcg-service" / "latest.json"
SERVICE_COMMAND = "arena.gcg_capture_service --daemon"


def cargo() -> str | None:
    home = Path.home()
    rustup = home / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    if rustup.is_file():
        return str(rustup)
    suffix = "cargo.exe" if os.name == "nt" else "cargo"
    matches = sorted((home / ".rustup" / "toolchains").glob(f"1.95.0-*/bin/{suffix}"))
    if matches:
        return str(matches[0])
    return shutil.which("cargo")


def build() -> None:
    program = cargo()
    if not program:
        raise SystemExit("Rust 1.95 cargo was not found")
    env = os.environ.copy()
    env["PATH"] = str(Path(program).parent) + os.pathsep + env.get("PATH", "")
    env["RUSTC"] = str(Path(program).with_name("rustc.exe" if os.name == "nt" else "rustc"))
    command = [program, "build", "--locked", "--release"]
    offline = subprocess.run(
        command[:3] + ["--offline"] + command[3:], cwd=SIDECAR, env=env
    )
    if offline.returncode:
        subprocess.run(command, cwd=SIDECAR, env=env, check=True)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return f'"{pid}"' in result.stdout
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def _service_record(output: Path) -> tuple[Path, dict]:
    record = output.resolve().with_name("service.json")
    return record, read_json(record)


def _write_service_record(output: Path, value: dict) -> None:
    record, _ = _service_record(output)
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(record)


def start(output: Path, *, build_if_missing: bool = True) -> dict:
    output = output.resolve()
    _, existing = _service_record(output)
    pid = int(existing.get("pid", 0) or 0)
    if pid_running(pid):
        return dict(
            status="already_running",
            pid=pid,
            record=str(_service_record(output)[0]),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "service.json"):
        output.with_name(name).unlink(missing_ok=True)
    binary = EXE
    if not binary.is_file():
        if not build_if_missing:
            raise FileNotFoundError(binary)
        build()
    log_path = output.with_name("service.log")
    log = log_path.open("ab")
    command = [
        sys.executable,
        "-m",
        "arena.gcg_capture_service",
        "--daemon",
        "--output",
        str(output),
    ]
    options = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            **options,
        )
    finally:
        log.close()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        control = read_json(output.with_name("service.json"))
        daemon_pid = int(control.get("pid", 0) or 0)
        if control and not control.get("running", True):
            detail = read_json(output.with_name("capture-status.json")).get("error")
            process.wait(timeout=3)
            raise RuntimeError(detail or f"capture service exited; see {log_path}")
        capture = read_json(output.with_name("capture-status.json"))
        if daemon_pid and pid_running(daemon_pid):
            if capture.get("state") == "listening":
                return dict(status="listening", pid=daemon_pid, log=str(log_path))
        elif process.poll() is not None and not control:
            break
        time.sleep(0.2)
    control = read_json(output.with_name("service.json"))
    daemon_pid = int(control.get("pid", 0) or 0)
    if daemon_pid and pid_running(daemon_pid):
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        detail = read_json(output.with_name("capture-status.json")).get("error")
        raise RuntimeError(detail or f"capture service did not start; see {log_path}")
    detail = read_json(output.with_name("capture-status.json")).get("error")
    if isinstance(detail, str) and detail:
        raise RuntimeError(detail)
    stderr = output.with_name("capture.stderr.log")
    if stderr.is_file():
        raise RuntimeError(
            stderr.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        )
    raise RuntimeError(f"capture service exited; see {log_path}")


def status(output: Path) -> dict:
    output = output.resolve()
    record = _service_record(output)[1]
    pid = int(record.get("pid", 0) or 0)
    running = pid_running(pid)
    if record and record.get("running") is not running:
        record["running"] = running
        _write_service_record(output, record)
    return dict(
        service="running" if running else "stopped",
        running=running,
        control=record,
        capture=read_json(output.with_name("capture-status.json")),
        latest=read_json(output),
    )


def stop(output: Path, *, timeout: float = 20) -> dict:
    output = output.resolve()
    _, record = _service_record(output)
    pid = int(record.get("pid", 0) or 0)
    was_running = pid_running(pid)
    if was_running:
        output.with_name("STOP").write_text("stop\n", encoding="utf-8")
    running = was_running
    deadline = time.monotonic() + timeout
    while running and time.monotonic() < deadline:
        time.sleep(0.2)
        running = pid_running(pid)
    if running:
        raise TimeoutError("Stop not confirmed; refusing to kill a PID from a file")
    record["running"] = False
    record["stopped_at"] = datetime.now(timezone.utc).isoformat()
    if record:
        _write_service_record(output, record)
    output.with_name("STOP").unlink(missing_ok=True)
    return dict(status="stopped" if was_running else "not_running", pid=pid)


def run(
    output: Path,
    *,
    once: bool = False,
    build_if_missing: bool = True,
    executable: Path | None = None,
    stop: threading.Event | None = None,
) -> dict:
    binary = executable or EXE
    if not binary.is_file():
        if not build_if_missing:
            raise FileNotFoundError(binary)
        build()
        binary = EXE
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stop_file = output.with_name("STOP")
    stop_file.unlink(missing_ok=True)
    raw = output.with_name("player-snapshots.jsonl")
    visible = output
    reducers = threading.Event()
    reducer_error: list[BaseException] = []

    def consume() -> None:
        try:
            serve(raw, visible, once=once, stop=reducers)
        except BaseException as error:
            reducer_error.append(error)
            reducers.set()

    reduce_thread = None
    if not once:
        reduce_thread = threading.Thread(target=consume, name="gcg-reducer", daemon=True)
        reduce_thread.start()
    command = [str(binary), str((SIDECAR / "keys" / "gi.json").resolve()), str(raw)]
    with output.with_name("capture.stderr.log").open("ab") as errors:
        options = {}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            **options,
        )
        if once:
            return dict(pid=process.pid, status="started", raw=str(raw), output=str(output))
        try:
            startup_deadline = time.monotonic() + 5
            while process.poll() is None and not (stop and stop.is_set()):
                status_path = output.with_name("capture-status.json")
                listening = False
                if status_path.is_file():
                    try:
                        snapshot = json.loads(status_path.read_text(encoding="utf-8"))
                        listening = snapshot.get("state") == "listening"
                    except (OSError, json.JSONDecodeError):
                        pass
                if listening:
                    startup_deadline = float("inf")
                elif time.monotonic() >= startup_deadline:
                    process.terminate()
                    break
                if stop_file.is_file():
                    break
                time.sleep(0.2)
        finally:
            reducers.set()
            if process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if reduce_thread:
                reduce_thread.join(timeout=5)
            stop_file.unlink(missing_ok=True)
    if reducer_error:
        raise reducer_error[0]
    status_path = output.with_name("capture-status.json")
    status = {}
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    if process.returncode and not status.get("error"):
        log = output.with_name("capture.stderr.log")
        if log.is_file():
            status["error"] = log.read_text(encoding="utf-8", errors="replace").strip()[-2000:]
    return dict(
        pid=process.pid,
        exit_code=process.returncode,
        listening=bool(status.get("state") == "listening"),
        status=status,
        raw=str(raw),
        output=str(output),
    )


def request_stop(output: Path) -> None:
    stop(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--build", action="store_true", help="build before starting")
    parser.add_argument("--no-build", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start", action="store_true", help="start the background service")
    action.add_argument("--status", action="store_true", help="show service and capture status")
    action.add_argument("--stop", action="store_true", help="stop the background service")
    action.add_argument("--daemon", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.build:
        build()
    if args.daemon:
        _write_service_record(
            args.output,
            dict(
                service="gcg-capture-control-v1",
                pid=os.getpid(),
                started_at=datetime.now(timezone.utc).isoformat(),
                command=[sys.executable, "-m", *SERVICE_COMMAND.split()],
                log=str(args.output.resolve().with_name("service.log")),
                running=True,
            ),
        )
    if args.start:
        result = start(args.output, build_if_missing=not args.no_build)
    elif args.status:
        result = status(args.output)
    elif args.stop:
        result = stop(args.output)
    elif args.daemon:
        result = run(args.output, build_if_missing=False)
        service = read_json(args.output.resolve().with_name("service.json"))
        _write_service_record(
            args.output,
            dict(
                service="gcg-capture-control-v1",
                pid=os.getpid(),
                started_at=service.get("started_at"),
                command=[sys.executable, "-m", *SERVICE_COMMAND.split()],
                log=str(args.output.resolve().with_name("service.log")),
                running=False,
                exit_code=result.get("exit_code"),
                stopped_at=datetime.now(timezone.utc).isoformat(),
            ),
        )
    else:
        result = run(args.output, build_if_missing=not args.no_build)
    print(json.dumps(result, ensure_ascii=False))
    if result.get("exit_code") or (
        not (args.start or args.status or args.stop or args.daemon)
        and not result.get("listening")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
