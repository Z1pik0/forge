import builtins
import json
import locale
import os
import queue
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from appworld import AppWorld
from openai.types.chat import ChatCompletionMessageToolCallUnion

from .environment import Environment
from .evaluation import Evaluation, Evaluator
from .tools import execute_tool


def _utf8_open(*args: Any, **kwargs: Any):
    mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
    if "b" not in mode and len(args) <= 3 and "encoding" not in kwargs:
        kwargs["encoding"] = "utf-8"
    return builtins.open(*args, **kwargs)


def _ensure_appworld_utf8() -> None:
    if sys.flags.utf8_mode or locale.getpreferredencoding(False).lower().replace("-", "") == "utf8":
        return
    from appworld import environment as appworld_environment
    from appworld.common import utils as appworld_utils

    for module in (appworld_utils, appworld_environment):
        if getattr(module, "open", None) is not _utf8_open:
            module.open = _utf8_open


@dataclass
class AppWorldEnvironment(Environment):
    world: AppWorld

    @property
    def instruction(self) -> str:
        return self.world.task.instruction

    def execute_tool(self, call: ChatCompletionMessageToolCallUnion) -> str:
        return execute_tool(self.world.execute, call)

    def task_completed(self) -> bool:
        return self.world.task_completed()


def _build_appworld_options(
    task_id: str,
    *,
    experiment_name: str,
    environment_url: str | None = None,
    remote_docker: bool = False,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "task_id": task_id,
        "experiment_name": experiment_name,
        "remote_environment_url": environment_url or None,
        "remote_docker": remote_docker if environment_url else False,
    }
    # AppWorld's local execution timeout uses signal.SIGALRM, which does not exist on Windows.
    if not environment_url and not hasattr(signal, "SIGALRM"):
        options["timeout_seconds"] = None
    return options


@contextmanager
def open_appworld_task(
    task_id: str,
    *,
    experiment_name: str,
    environment_url: str | None = None,
    remote_docker: bool = False,
) -> Iterator[AppWorldEnvironment]:
    _ensure_appworld_utf8()
    options = _build_appworld_options(
        task_id, experiment_name=experiment_name, environment_url=environment_url, remote_docker=remote_docker,
    )
    with AppWorld(**options) as world:
        yield AppWorldEnvironment(world)


def _worker_stdio_main() -> None:
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    protocol_out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    _ensure_appworld_utf8()
    from appworld import AppWorld as WorkerAppWorld

    world: Any = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            request = json.loads(line)
            if request is None:
                break
            cmd = request["cmd"]
            payload = request.get("payload")
            try:
                if cmd == "open":
                    world = WorkerAppWorld(**payload)
                    response: dict[str, Any] = {
                        "ok": True,
                        "result": {
                            "instruction": world.task.instruction,
                            "output_directory": str(Path(world.output_directory).resolve()),
                        },
                    }
                elif cmd == "execute":
                    response = {"ok": True, "result": world.execute(payload)}
                elif cmd == "task_completed":
                    response = {"ok": True, "result": bool(world.task_completed())}
                elif cmd == "evaluate":
                    tracker = world.evaluate()
                    response = {
                        "ok": True,
                        "result": {
                            "pass_count": tracker.pass_count,
                            "num_tests": tracker.num_tests,
                            "success": tracker.success,
                            "passes": tracker.passes,
                            "failures": tracker.failures,
                        },
                    }
                elif cmd == "close":
                    if world is not None:
                        world.close()
                        world = None
                    response = {"ok": True, "result": None}
                else:
                    response = {"ok": False, "error_type": "ValueError", "error": f"Unknown worker command: {cmd}"}
            except Exception as error:
                if cmd == "open" and world is not None:
                    try:
                        world.close()
                    except Exception:
                        pass
                    world = None
                response = {"ok": False, "error_type": type(error).__name__, "error": str(error)}
            protocol_out.write(json.dumps(response, ensure_ascii=False, default=str) + "\n")
            protocol_out.flush()
    finally:
        if world is not None:
            try:
                world.close()
            except Exception:
                pass
        protocol_out.close()


class _WorkerProcessSlot:
    def __init__(self, appworld_root: str) -> None:
        self.appworld_root = appworld_root
        self.process: subprocess.Popen[str] | None = None

    def ensure_started(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        env = {**os.environ, "APPWORLD_ROOT": self.appworld_root, "PYTHONUTF8": "1"}
        self.process = subprocess.Popen(
            [sys.executable, "-c", "from forge.appworld_adapter import _worker_stdio_main; _worker_stdio_main()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

    def call(self, cmd: str, payload: Any = None) -> Any:
        self.ensure_started()
        assert self.process is not None and self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps({"cmd": cmd, "payload": payload}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        if not raw:
            code = self.process.poll()
            self.close()
            raise RuntimeError(f"AppWorld worker exited unexpectedly (code={code})")
        response = json.loads(raw)
        if not response["ok"]:
            raise RuntimeError(f"AppWorld worker {response['error_type']}: {response['error']}")
        return response["result"]

    def reset_on_error(self) -> None:
        self.close()

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.stdin is not None:
            try:
                if self.process.poll() is None:
                    self.process.stdin.write("null\n")
                    self.process.stdin.flush()
            except OSError:
                pass
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.process.stdout is not None:
            try:
                self.process.stdout.close()
            except OSError:
                pass
        self.process = None


class _WorkerWorldProxy:
    def __init__(self, slot: _WorkerProcessSlot, instruction: str, output_directory: str) -> None:
        self._slot = slot
        self.task = SimpleNamespace(instruction=instruction)
        self.output_directory = output_directory

    def execute(self, code: str) -> str:
        return self._slot.call("execute", code)

    def task_completed(self) -> bool:
        return self._slot.call("task_completed")

    def evaluate(self) -> SimpleNamespace:
        return SimpleNamespace(**self._slot.call("evaluate"))


class AppWorldPool:
    """Process-isolated AppWorld session pool for concurrent local evaluation."""

    def __init__(
        self,
        max_workers: int = 1,
        *,
        environment_url: str | None = None,
        remote_docker: bool = False,
        appworld_root: str | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.max_workers = max_workers
        self.environment_url = environment_url
        self.remote_docker = remote_docker
        self.appworld_root = appworld_root or os.environ.get("APPWORLD_ROOT", str(Path(".cache/appworld").resolve()))
        self._slots: queue.Queue[_WorkerProcessSlot] | None = None
        self._all_slots: list[_WorkerProcessSlot] = []
        if max_workers > 1 and not environment_url:
            self._slots = queue.Queue()
            for _ in range(max_workers):
                slot = _WorkerProcessSlot(self.appworld_root)
                self._all_slots.append(slot)
                self._slots.put(slot)

    def __enter__(self) -> "AppWorldPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def open(self, task_id: str, *, experiment_name: str) -> Iterator[AppWorldEnvironment]:
        if self._slots is None:
            with open_appworld_task(
                task_id,
                experiment_name=experiment_name,
                environment_url=self.environment_url,
                remote_docker=self.remote_docker,
            ) as env:
                yield env
            return

        slot = self._slots.get()
        opened = False
        broken = False
        try:
            options = _build_appworld_options(task_id, experiment_name=experiment_name)
            info = slot.call("open", options)
            opened = True
            proxy: Any = _WorkerWorldProxy(slot, info["instruction"], info["output_directory"])
            yield AppWorldEnvironment(proxy)
        except BaseException:
            broken = True
            raise
        finally:
            if broken:
                slot.reset_on_error()
            elif opened:
                try:
                    slot.call("close")
                except Exception:
                    slot.reset_on_error()
            self._slots.put(slot)

    def close(self) -> None:
        for slot in self._all_slots:
            slot.close()
        self._all_slots.clear()


class AppWorldEvaluator(Evaluator[AppWorldEnvironment]):
    def evaluate(self, environment: AppWorldEnvironment) -> Evaluation:
        tracker = environment.world.evaluate()
        output_dir = Path(environment.world.output_directory).resolve()
        num_tests = tracker.num_tests
        return Evaluation(
            score=tracker.pass_count / num_tests if num_tests else 0.0,
            success=num_tests > 0 and tracker.success,
            feedback={
                "pass_count": tracker.pass_count,
                "num_tests": num_tests,
                "failures": tracker.failures,
            },
            trace_path=str(output_dir / "logs" / "environment_io.md"),
            report_path=str(output_dir / "evaluation" / "report.md"),
        )
