import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from arena import gcg_capture_service


class CaptureLauncherTest(unittest.TestCase):
    def test_stop_file_gracefully_stops_sidecar_and_reducer(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "latest.json"
            fake = Path(directory) / "capture.exe"
            fake.touch()

            class Process:
                pid = 4242
                returncode = 0

                def __init__(self, command, **kwargs):
                    self.command = command
                    self.terminated = False

                def poll(self):
                    return None

                def terminate(self):
                    self.returncode = 0
                    self.terminated = True

                def wait(self, timeout=None):
                    self.returncode = 0
                    if self.returncode is None:
                        raise gcg_capture_service.subprocess.TimeoutExpired("capture", timeout)
                    return self.returncode

            def reducer(source, target, once=False, stop=None):
                target.write_text("{}", encoding="utf-8")
                while not stop.wait(0.01):
                    pass

            process = None

            def launch_process(command, **kwargs):
                nonlocal process
                process = Process(command, **kwargs)
                return process

            with mock.patch.object(gcg_capture_service.subprocess, "Popen", launch_process):
                with mock.patch.object(gcg_capture_service, "serve", reducer):
                    stop = threading.Event()
                    result = {}

                    def launch():
                        result.update(gcg_capture_service.run(
                            output,
                            executable=fake,
                            build_if_missing=False,
                            stop=stop,
                        ))

                    thread = threading.Thread(target=launch)
                    thread.start()
                    deadline = __import__("time").monotonic() + 2
                    stop_file = output.with_name("STOP")
                    while not output.exists() and __import__("time").monotonic() < deadline:
                        continue
                    stop_file.touch()
                    thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result["exit_code"], 0)
            self.assertFalse(result["listening"])
            self.assertFalse(stop_file.exists())
            self.assertFalse(process.terminated)

    def test_build_falls_back_to_online_after_offline_failure(self):
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            return type("Result", (), {"returncode": 1 if "--offline" in command else 0})()

        with mock.patch.object(gcg_capture_service, "cargo", return_value="cargo.exe"):
            with mock.patch.object(gcg_capture_service.subprocess, "run", run):
                gcg_capture_service.build()
        self.assertIn("--offline", calls[0])
        self.assertNotIn("--offline", calls[1])

    def test_cargo_prefers_rustup_toolchain_selector(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            rustup = home / ".cargo" / "bin"
            rustup.mkdir(parents=True)
            executable = rustup / ("cargo.exe" if __import__("os").name == "nt" else "cargo")
            executable.touch()
            with mock.patch.object(gcg_capture_service.Path, "home", return_value=home):
                self.assertEqual(Path(gcg_capture_service.cargo()), executable)

    def test_background_start_status_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "latest.json"
            fake = Path(directory) / "capture.exe"
            fake.touch()

            class Process:
                pid = 5511

                def poll(self):
                    return None

            running = {Process.pid}
            with mock.patch.object(gcg_capture_service, "EXE", fake), mock.patch.object(
                gcg_capture_service.subprocess,
                "Popen",
                return_value=Process(),
            ), mock.patch.object(
                gcg_capture_service,
                "pid_running",
                side_effect=lambda pid: pid in running,
            ), mock.patch.object(
                gcg_capture_service,
                "read_json",
                side_effect=lambda path: (
                    {"pid": Process.pid, "running": True}
                    if path.name == "service.json"
                    else {"state": "listening"}
                    if path.name == "capture-status.json"
                    else {}
                ),
            ), mock.patch.object(gcg_capture_service.time, "sleep"):
                started = gcg_capture_service.start(output, build_if_missing=False)
                current = gcg_capture_service.status(output)
                running.clear()
                stopped = gcg_capture_service.stop(output)
            self.assertEqual(started["pid"], Process.pid)
            self.assertEqual(current["service"], "running")
            self.assertTrue(current["running"])
            self.assertEqual(stopped["status"], "not_running")

    def test_stop_removes_pending_file_when_service_is_not_running(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "latest.json"
            stop_file = output.with_name("STOP")
            stop_file.touch()
            with mock.patch.object(gcg_capture_service, "pid_running", return_value=False):
                result = gcg_capture_service.stop(output)
            self.assertEqual(result["status"], "not_running")
            self.assertFalse(stop_file.exists())

    def test_once_does_not_start_a_reducer(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "latest.json"
            fake = Path(directory) / "capture.exe"
            fake.touch()
            called = []

            class Process:
                pid = 7
                returncode = None

                def __init__(self, command, **kwargs):
                    called.append(command)

                def poll(self):
                    return self.returncode

            with mock.patch.object(gcg_capture_service.subprocess, "Popen", Process):
                result = gcg_capture_service.run(
                    output, once=True, executable=fake, build_if_missing=False
                )
            self.assertEqual(result["status"], "started")
            self.assertEqual(len(called), 1)
            self.assertFalse(output.with_name("STOP").exists())

    def test_stderr_is_exposed_as_start_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "latest.json"
            fake = Path(directory) / "capture.exe"
            fake.touch()

            class Process:
                pid = 8
                returncode = 1

                def __init__(self, command, **kwargs):
                    self.returncode = 1
                    output.with_name("capture-status.json").write_text(
                        '{"state":"starting"}', encoding="utf-8"
                    )
                    output.with_name("capture.stderr.log").write_text(
                        "pktmon access denied", encoding="utf-8"
                    )

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    return self.returncode

            with mock.patch.object(gcg_capture_service.subprocess, "Popen", Process):
                with mock.patch.object(gcg_capture_service, "serve", lambda *a, **k: None):
                    result = gcg_capture_service.run(
                        output, executable=fake, build_if_missing=False
                    )
            self.assertIn("access denied", result["status"]["error"])


if __name__ == "__main__":
    unittest.main()
