"""One-line progress for long per-case loops, with an ETA from the median case time."""

import statistics
import time


def duration(seconds):
    """Compact elapsed time: 42s, 4m10s, 1h02m."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def estimate(seconds):
    """Rounded remaining time: ~40s, ~15m, ~1h05m."""
    if seconds < 60:
        return f"~{int(round(seconds))}s"
    if seconds < 3600:
        return f"~{int(round(seconds / 60))}m"
    minutes = int(round(seconds / 60))
    return f"~{minutes // 60}h{minutes % 60:02d}m"


class Progress:
    """Print "[12/56] validation <token> 21 s | elapsed 4m10s | ETA ~15m" per item."""

    def __init__(self, total, label, clock=time.monotonic):
        self.total, self.label, self.clock = total, label, clock
        self.start = self.last = clock()
        self.durations = []

    def line(self, token, note=""):
        """Record one finished item and return its progress line."""
        now = self.clock()
        self.durations.append(now - self.last)
        self.last = now
        done = len(self.durations)
        remaining = max(self.total - done, 0)
        eta = estimate(statistics.median(self.durations) * remaining) if remaining else "done"
        text = (
            f"[{done}/{self.total}] {self.label} {token} {self.durations[-1]:.0f} s"
            f" | elapsed {duration(now - self.start)} | ETA {eta}"
        )
        return f"{text} | {note}" if note else text

    def step(self, token, note=""):
        """Record one finished item and print its progress line."""
        text = self.line(token, note)
        print(text, flush=True)
        return text
