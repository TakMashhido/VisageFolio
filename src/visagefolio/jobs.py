"""One background worker: GPU jobs run in order, report progress, and can be stopped. Long background jobs step aside for others."""

from __future__ import annotations

import itertools
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .library import Cancelled

log = logging.getLogger("visagefolio.jobs")
COUNT = re.compile(r"([\d,]+) of ([\d,]+)")


@dataclass
class Job:
    id: int
    kind: str
    key: str
    title: str
    fn: Callable[[Job], Any] = field(repr=False)
    state: str = "queued"               # queued | running | done | failed | cancelled
    message: str = ""
    progress: float = 0.0
    result: Any = None
    error: str | None = None
    background: bool = False            # steps aside for any other job, and carries on after it
    private: bool = False               # listed only for those who may know about it, and never recorded
    queued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    steps: list[dict] = field(default_factory=list)      # each part of the job, in the order it first came up
    left: float | None = None           # seconds until the current step is through, once that can be told
    stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _aside: bool = field(default=False, repr=False)
    _step: dict | None = field(default=None, repr=False)
    _since: tuple[float, int] | None = field(default=None, repr=False)

    def report(self, message: str, fraction: float) -> None:
        """Say what is happening, as “Step” or “Step: 12 of 340 (…)”. The counts give the time left."""
        now, name = time.time(), message.split(":")[0]
        self.message, self.progress = message, float(min(max(fraction, 0), 1))
        if self._step is None or self._step["name"] != name:
            if self._step:
                self._step["seconds"] += now - self._step["at"]
            step = next((s for s in self.steps if s["name"] == name), None)
            if step is None:
                step = {"name": name, "at": now, "seconds": 0.0, "done": None, "total": None}
                self.steps = [*self.steps, step]
            step["at"], self._step, self._since, self.left = now, step, None, None
        if m := COUNT.search(message):
            done, total = (int(x.replace(",", "")) for x in m.groups())
            self._step["done"], self._step["total"] = done, total
            if self._since is None or done < self._since[1]:
                self._since = (now, done)
            t0, first = self._since
            self.left = (total - done) * (now - t0) / (done - first) if done > first and now - t0 > 3 else None

    def close(self) -> None:
        self.finished_at, self.left = time.time(), None
        if self._step:
            self._step["seconds"] += self.finished_at - self._step["at"]
            self._step = None

    def requeue(self) -> None:
        """Back to waiting, after stepping aside for another job."""
        self.close()
        self.state, self.started_at, self.finished_at, self._aside, self.stop = "queued", None, None, False, threading.Event()

    def public(self) -> dict:
        now, current = time.time(), self._step
        steps = [{**{k: s[k] for k in ("name", "done", "total")}, "current": s is current,
                  "seconds": s["seconds"] + (now - s["at"] if s is current else 0)} for s in self.steps]
        return {**{k: getattr(self, k) for k in ("id", "kind", "key", "title", "state", "message", "progress", "result", "error",
                                                 "queued_at", "started_at", "finished_at", "left")}, "steps": steps}


class JobRunner:
    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self._queue: deque[Job] = deque()
        self._recent: deque[Job] = deque(maxlen=20)
        self._wake = threading.Condition()
        self._current: Job | None = None
        self.before: Callable[[], None] = lambda: None       # runs ahead of every job
        self.after: Callable[[dict], None] = lambda _: None  # gets every job that ran, once it has ended
        self._closing = False
        self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
        self._thread.start()

    def submit(self, kind: str, title: str, fn: Callable[[Job], Any], key: str = "", background: bool = False,
               private: bool = False) -> Job:
        """Queue a job. An identical one that has not started yet is reused instead of piling up."""
        with self._wake:
            for j in self._queue:
                if j.kind == kind and j.key == key:
                    return j
            job = Job(next(self._ids), kind, key, title, fn, background=background, private=private)
            self._queue.append(job)
            now = self._current
            if now and now.background and not background and not now.stop.is_set():
                now._aside = True
                now.stop.set()
            self._wake.notify()
            return job

    def cancel(self, job_id: int) -> bool:
        with self._wake:
            for j in list(self._queue):
                if j.id == job_id:
                    self._queue.remove(j)
                    j.state, j.finished_at = "cancelled", time.time()
                    self._recent.append(j)
                    return True
            if self._current and self._current.id == job_id:
                self._current._aside = False         # stopped for good, even if it was about to step aside
                self._current.stop.set()
                return True
        return False

    def snapshot(self, private: bool = False) -> list[dict]:
        with self._wake:
            active = ([self._current] if self._current else []) + sorted(self._queue, key=lambda j: j.background)
            return [j.public() for j in [*active, *reversed(self._recent)] if private or not j.private]

    def forget(self, title: str) -> None:
        """Drop jobs with this title: those that ended from the list, and those that wait from the queue."""
        with self._wake:
            self._recent = deque((j for j in self._recent if j.title != title), maxlen=self._recent.maxlen)
            self._queue = deque(j for j in self._queue if j.title != title)

    def running(self) -> Job | None:
        with self._wake:
            return self._current

    def busy(self) -> bool:
        with self._wake:
            return self._current is not None or bool(self._queue)

    def wait_idle(self, timeout: float = 60) -> None:
        end = time.time() + timeout
        while self.busy():
            if time.time() > end:
                raise TimeoutError("jobs still running")
            time.sleep(0.02)

    def close(self) -> None:
        with self._wake:
            self._closing = True
            self._queue.clear()
            if self._current:
                self._current.stop.set()
            self._wake.notify()
        self._thread.join(timeout=20)

    def _loop(self) -> None:
        while True:
            with self._wake:
                while not self._queue and not self._closing:
                    self._wake.wait()
                if self._closing:
                    return
                job = next((j for j in self._queue if not j.background), self._queue[0])
                self._queue.remove(job)
                self._current = job
                job.state, job.started_at = "running", time.time()
            try:
                self.before()
                job.result = job.fn(job)
                state, job.progress = "done", 1.0
            except Cancelled:
                with self._wake:
                    if job._aside and not self._closing:
                        job.requeue()
                        self._current = None
                        if not any(j.kind == job.kind and j.key == job.key for j in self._queue):
                            self._queue.append(job)
                        continue
                state = "cancelled"
            except ValueError as e:                  # expected, already phrased for the user
                state, job.error = "failed", str(e)
            except Exception as e:
                log.exception("Job %s failed", "" if job.private else job.title)
                state, job.error = "failed", f"{type(e).__name__}: {e}"
            job.close()
            try:
                if not job.private:
                    self.after({**job.public(), "state": state})    # first, so whoever sees it end also finds it here
            except Exception:
                log.exception("Could not keep a record of %s", job.title)
            job.state = state
            with self._wake:
                self._recent.append(job)
                self._current = None
