"""Independent teacher limits prevent one provider throttling the whole run."""

import threading
import time


def worker_counts(total, active=None):
    if type(total) is not int or not 9 <= total <= 256:
        raise ValueError("Total concurrency must be between 9 and 256")
    teachers = ["large", "beam", "inkling", "muse", "ergo", "maverick", "nemotron"]
    active = set(teachers + ["large3"]) if active is None else set(active)
    selected = [t for t in teachers if t in active]
    large3 = 2 if "large3" in active else 0
    base, extra = divmod(total - large3, len(selected)) if selected else (0, 0)
    counts = dict.fromkeys(teachers + ["large3"], 0)
    counts.update({t: base + (i < extra) for i, t in enumerate(selected)})
    counts["large3"] = large3
    return counts


class TeacherLimiter:
    def __init__(self, minimum_interval=0.0):
        self.minimum_interval = minimum_interval
        self.next_start = 0.0
        self.blocked_until = 0.0
        self.lock = threading.Lock()

    def wait(self, stop):
        while not stop.is_set():
            with self.lock:
                now = time.monotonic()
                delay = max(self.next_start, self.blocked_until) - now
                if delay <= 0:
                    self.next_start = now + self.minimum_interval
                    return True
            stop.wait(min(delay, 5))
        return False

    def rate_limited(self, delay):
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.monotonic() + delay)
            self.minimum_interval = min(6.0, max(0.25, self.minimum_interval * 1.2))
