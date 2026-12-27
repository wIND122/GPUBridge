"""Single-producer, single-consumer nonblocking interface for a render loop."""

import queue
import threading

from .gpu import GPU
from .scheduler import connect


class AsyncBaker:
    """One outstanding bake, including its unread result. All I/O runs off-thread."""

    def __init__(self, scene, remote_factory=None, local_factory=GPU):
        self._jobs = queue.SimpleQueue()
        self._results = queue.SimpleQueue()
        self._busy = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._work,
            args=(scene, local_factory, remote_factory),
            name="lighting-coordinator",
            daemon=True,
        )
        self._thread.start()

    def submit(self):
        """Return False immediately when busy or closed. Keep drawing the previous cache."""
        if self._closed or self._busy:
            return False
        self._busy = True
        self._jobs.put(True)
        return True

    def poll(self):
        """Return a finished Bake, None while pending, or raise the background error."""
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            return None
        self._busy = False
        if isinstance(result, Exception):
            self._closed = True
            raise result
        return result

    def close(self):
        """Request shutdown without joining any thread."""
        if not self._closed:
            self._closed = True
            self._jobs.put(False)

    def _work(self, scene, local_factory, remote_factory):
        try:
            with connect(scene, local_factory(), remote_factory, allow_fallback=True) as engine:
                while self._jobs.get():
                    self._results.put(engine.bake())
        except Exception as exc:  # noqa: BLE001 - forward background errors to poll()
            self._results.put(exc)
