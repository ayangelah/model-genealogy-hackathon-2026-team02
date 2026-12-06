"""Independent teacher limits prevent one provider throttling the whole run."""

import threading
import time


def worker_counts(total, active=None):
    if type(total) is not int or not 9 <= total <= 256:
        raise ValueError("Total concurrency must be between 9 and 256")
    teachers = ["large", "beam", "inkling", "muse", "ergo", "maverick", "nemotron"]
    active = set(teachers + ["large3"]) if active is None else set(active)
    selected = [t for t in teachers if t in active]
    large3 = min(8, total - len(selected)) if "large3" in active else 0
    base, extra = divmod(total - large3, len(selected)) if selected else (0, 0)
    counts = dict.fromkeys(teachers + ["large3"], 0)
    counts.update({t: base + (i < extra) for i, t in enumerate(selected)})
    counts["large3"] = large3
    return counts


class TeacherLimiter:
    def __init__(self, minimum_interval=0.0, recovery_floor=0.25):
        self.minimum_interval = minimum_interval
        self.recovery_floor = recovery_floor
        self.last_adjustment = time.monotonic()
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
            self.last_adjustment = time.monotonic()
            self.blocked_until = max(self.blocked_until, time.monotonic() + delay)
            self.minimum_interval = min(6.0, max(0.25, self.minimum_interval * 1.2))

    def succeeded(self):
        """Recover gradually, at most once per minute, without shortening cooldowns."""
        with self.lock:
            now = time.monotonic()
            if now >= self.blocked_until and now - self.last_adjustment >= 60:
                if self.minimum_interval > self.recovery_floor:
                    self.minimum_interval = max(self.recovery_floor, self.minimum_interval * 0.8)
                self.last_adjustment = now
