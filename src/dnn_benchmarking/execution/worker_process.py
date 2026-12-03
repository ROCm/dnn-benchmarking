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
from typing import Any

from ..metrics._subprocess import _kill_tree
from .timing import StallFallbackError


class WorkerError(RuntimeError):
    """The worker failed to complete a request."""


class WorkerProcess:
    """Start on demand, and discard the child on transport failure or timeout."""

    def __init__(self, module: str, label: str, env: Callable[[Path], dict[str, str]]):
        self._argv = [sys.executable, "-m", module]
        self._label = label
        self._env = env
        self._root = tempfile.TemporaryDirectory(prefix="dnn-bench-worker-")
        self.root = Path(self._root.name)
        self._log = self.root / "worker.log"
        self._proc: subprocess.Popen[str] | None = None
        self._reader: Thread | None = None
        self._responses: Queue[str] = Queue()

    def _start(self) -> subprocess.Popen[str]:
        if self._proc is None:
            with self._log.open("wb") as log:
                proc = subprocess.Popen(
                    self._argv,
                    env=self._env(self.root),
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

    def _diagnostic(self) -> str:
        try:
            with self._log.open("rb") as log:
                log.seek(max(0, self._log.stat().st_size - 8192))
                lines = log.read().decode(errors="replace").strip().splitlines()
        except OSError:
            return "no output"
        errors = [line for line in lines if "error" in line.lower()]
        return (errors or lines or ["no output"])[-1]

    def request(self, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        """Run one request. Zero disables the timeout."""
        message = json.dumps(payload) + "\n"
        # Requests carry metadata only. Large tensors travel in files so a
        # request cannot fill a pipe while the parent waits for a reply.
        if len(message) > 4096:
            raise WorkerError(f"{self._label}: request metadata exceeds 4096 bytes")
        try:
            proc = self._start()
            proc.stdin.write(message)
            proc.stdin.flush()
            line = self._responses.get(timeout=timeout_s or None)
            if not line:
                raise OSError(f"exited unexpectedly (status {proc.poll()})")
            response = json.loads(line)
            if not isinstance(response, dict):
                raise ValueError("invalid worker response")
        except Empty:
            self._stop(kill=True)
            raise WorkerError(
                f"{self._label} timed out after {timeout_s} s (--oracle-timeout): "
                f"{self._diagnostic()}"
            ) from None
        except (OSError, ValueError) as e:
            self._stop(kill=True)
            raise WorkerError(f"{self._label}: {e}: {self._diagnostic()}") from e
        except BaseException:
            self._stop(kill=True)
            raise
        if response.get("stall"):
            raise StallFallbackError(response["stall"])
        if response.get("error"):
            raise WorkerError(response["error"])
        return response

    def _stop(self, *, kill: bool = False) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        if kill:
            _kill_tree(proc)
        try:
            proc.stdin.close()  # EOF tells an idle child to exit.
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait(timeout=5)
        if self._reader is not None:
            self._reader.join(timeout=1)
            self._reader = None

    def close(self) -> None:
        try:
            self._stop()
        finally:
            self._root.cleanup()


def serve(dispatch: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    """Keep native and Python output off the request channel."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdin.reconfigure(encoding="utf-8")
        for line in sys.stdin:
            try:
                response = dispatch(json.loads(line))
            except StallFallbackError as e:
                response = {"stall": str(e)}
            except Exception as e:
                response = {"error": f"{type(e).__name__}: {e}"}
            reply.write(json.dumps(response) + "\n")
            reply.flush()
