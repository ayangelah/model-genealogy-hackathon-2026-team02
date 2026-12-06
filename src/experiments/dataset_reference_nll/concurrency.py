"""Independent teacher limits prevent one provider throttling the whole run."""

from email.utils import parsedate_to_datetime

import threading
import time


def retry_delay(value, now=None):
    try:
        return max(2.0, float(value))
    except (ValueError, TypeError):
        try:
            return max(2.0, parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now))
        except (ValueError, TypeError, OverflowError):
            return 10.0


def worker_counts(total, active=None):
    if type(total) is not int or not 9 <= total <= 256:
        raise ValueError("Total concurrency must be between 9 and 256")
    teachers = ["large", "beam", "inkling", "muse", "ergo", "maverick", "nemotron"]
    active = set(teachers + ["large3"]) if active is None else set(active)
    selected = [t for t in teachers + ["large3"] if t in active]
    base, extra = divmod(total, len(selected)) if selected else (0, 0)
    counts = dict.fromkeys(teachers + ["large3"], 0)
    counts.update({t: base + (i < extra) for i, t in enumerate(selected)})
    return counts



class TeacherLimiter:
    def __init__(self, minimum_interval=0.0, recovery_floor=0.0):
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
            now = time.monotonic()
            self.last_adjustment = now
            # Concurrent 429s extend cooldown without multiplying the same burst.
            if now >= self.blocked_until:
                self.minimum_interval = max(0.05, self.minimum_interval * 2)
            self.blocked_until = max(self.blocked_until, now + delay)

    def succeeded(self):
        """Double pacing rate every ten successful seconds; preserve provider cooldowns."""
        with self.lock:
            now = time.monotonic()
            if now >= self.blocked_until and now - self.last_adjustment >= 10:
                if self.minimum_interval > self.recovery_floor:
                    self.minimum_interval = max(self.recovery_floor, self.minimum_interval * 0.5)
                self.last_adjustment = now
