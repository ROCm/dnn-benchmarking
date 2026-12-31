# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""A serial request channel to a child that owns one GPU runtime and state."""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any, TextIO

from ..common.exceptions import InputGenerationError, UnsupportedGraphError
from ..metrics._diagnostic import warn_once
from ..metrics._subprocess import _kill_tree
from .timing import StallFallbackError


class WorkerError(RuntimeError):
    """The worker failed to complete a request."""


class WorkerTimeout(WorkerError):
    pass


class WorkerExited(WorkerError):
    def __init__(self, label: str, returncode: int | None, diagnostic: str):
        self.returncode = returncode
        self.diagnostic = diagnostic
        super().__init__(
            f"{label}: exited unexpectedly (status {returncode}): {diagnostic}"
        )


class WorkerProcess:
    """Start on demand, and discard the child on transport failure or timeout."""

    def __init__(
        self,
        module: str,
        label: str,
        env: Callable[[Path], dict[str, str]],
        *,
        before_stop: Callable[[], None] | None = None,
        entrypoint: str = "main",
    ):
        self._argv = [sys.executable, "-m", "dnn_benchmarking.worker_entry", module]
        if entrypoint != "main":
            self._argv.append(entrypoint)
        self._label = label
        self._env = env
        self._before_stop = before_stop
        self._root = tempfile.TemporaryDirectory(
            prefix="dnn-bench-worker-", ignore_cleanup_errors=True
        )
        self.root = Path(self._root.name)
        self._log = self.root / "worker.log"
        self._log.touch()
        self._log_start = 0
        self._proc: subprocess.Popen[str] | None = None
        self._reader: Thread | None = None
        self._responses: Queue[str] = Queue()

    def _start(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is not None:
            self._stop()
        if self._proc is None:
            with self._log.open("wb") as log:
                proc = subprocess.Popen(
                    self._argv,
                    env={
                        **self._env(self.root),
                        "DNN_BENCH_WORKER_PARENT_PID": str(os.getpid()),
                        "PYTHONUNBUFFERED": "1",
                    },
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    encoding="utf-8",
                    start_new_session=os.name != "nt",
                )
            self._proc = proc
            self._responses = Queue()
            self._reader = Thread(
                target=self._read, args=(proc, self._responses), daemon=True
            )
            self._reader.start()
        return self._proc

    @staticmethod
    def _read(proc: subprocess.Popen[str], responses: Queue[str]) -> None:
        try:
            with proc.stdout as stream:
                for line in stream:
                    responses.put(line)
        finally:
            responses.put("")

    def diagnostic(self) -> str:
        try:
            with self._log.open("rb") as log:
                log.seek(max(self._log_start, self._log.stat().st_size - 8192))
                lines = log.read().decode(errors="replace").strip().splitlines()
        except OSError:
            return "no output"
        errors = [line for line in lines if "error" in line.lower()]
        return (errors or lines or ["no output"])[-1]

    def request(self, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        """Run one request. Zero disables the timeout."""
        return self._request(payload, timeout_s)

    def request_if_running(self, payload: dict[str, Any], timeout_s: int) -> None:
        """Send a request without starting or restarting the child."""
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self._request(payload, timeout_s, proc)

    def _request(
        self,
        payload: dict[str, Any],
        timeout_s: int,
        proc: subprocess.Popen[str] | None = None,
    ) -> dict[str, Any]:
        message = json.dumps(payload) + "\n"
        # Requests carry metadata only. Large tensors travel in files so a
        # request cannot fill a pipe while the parent waits for a reply.
        if len(message.encode("utf-8")) > 4096:
            raise WorkerError(f"{self._label}: request metadata exceeds 4096 bytes")
        try:
            if proc is not None or (
                self._proc is not None and self._proc.poll() is None
            ):
                self._log_start = self._log.stat().st_size
            else:
                self._log_start = 0
            if proc is None:
                proc = self._start()
            proc.stdin.write(message)
            proc.stdin.flush()
            line = self._responses.get(timeout=timeout_s or None)
            if not line:
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
                self._stop(kill=True)
                raise WorkerExited(self._label, proc.returncode, self.diagnostic())
            response = json.loads(line)
            if not isinstance(response, dict):
                raise ValueError("invalid worker response")
        except Empty:
            self._stop(kill=True)
            raise WorkerTimeout(
                f"{self._label} timed out after {timeout_s} s (--oracle-timeout): "
                f"{self.diagnostic()}"
            ) from None
        except (OSError, ValueError) as e:
            self._stop(kill=True)
            raise WorkerError(f"{self._label}: {e}: {self.diagnostic()}") from e
        except BaseException:
            self._stop(kill=True)
            raise
        if response.get("stall"):
            raise StallFallbackError(response["stall"])
        if "input_error" in response:
            raise InputGenerationError(response["input_error"])
        if "unsupported" in response:
            raise UnsupportedGraphError(response["unsupported"])
        if response.get("error"):
            raise WorkerError(response["error"])
        return response

    def _stop(self, *, kill: bool = False) -> None:
        if self._proc is None:
            return
        try:
            if self._before_stop is not None:
                self._before_stop()
        except Exception as e:
            warn_once("worker", f"{self._label}: cleanup before shutdown failed: {e}")
        finally:
            self._shutdown(kill)

    def _shutdown(self, kill: bool) -> None:
        proc, self._proc = self._proc, None
        try:
            proc.stdin.close()  # EOF tells an idle child to exit.
        except OSError:
            pass
        if not kill:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                kill = True
        if kill:
            _kill_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self._reader is not None:
            self._reader.join(timeout=1)
            self._reader = None

    def close(self, *, kill: bool = False) -> None:
        try:
            self._stop(kill=kill)
        finally:
            self._root.cleanup()


def serve(dispatch: Callable[[dict[str, Any]], dict[str, Any]], reply: TextIO) -> None:
    """Read JSON lines from stdin and respond through the reserved stream."""
    sys.stdin.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        try:
            encoded = json.dumps(dispatch(json.loads(line)))
        except StallFallbackError as e:
            encoded = json.dumps({"stall": str(e)})
        except InputGenerationError as e:
            encoded = json.dumps({"input_error": str(e)})
        except UnsupportedGraphError as e:
            encoded = json.dumps({"unsupported": str(e)})
        except Exception as e:
            encoded = json.dumps({"error": f"{type(e).__name__}: {e}"})
        reply.write(encoded + "\n")
        reply.flush()
