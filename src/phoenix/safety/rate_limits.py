import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic, time


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(f"PHOENIX_{name}", str(default))))
    except ValueError:
        return 0


def retry_seconds(header: str | None) -> float:
    if header:
        try:
            seconds = int(header)
            if seconds >= 0:
                return max(1, float(seconds))
        except (ValueError, OverflowError):
            try:
                return max(1, parsedate_to_datetime(header).timestamp() - time())
            except (ValueError, TypeError, OverflowError, OSError):
                pass
    return 60


@dataclass
class Reservation:
    started: float
    tokens: int


class RateLimits:
    def __init__(self, clock: Callable[[], float] = monotonic, *, research: bool = False):
        self.research = research
        self.clock = clock
        self.lock = Lock()
        self.sessions: dict[str, deque[float]] = {}
        self.chat_requests: deque[float] = deque()
        self.attempts: dict[str, deque[Reservation]] = {}
        self.cooldowns: dict[str, float] = {}

    def admit(self, session_id: str) -> bool:
        with self.lock:
            now = self.clock()
            for key, times in list(self.sessions.items()):
                if times[-1] <= now - 3600:
                    del self.sessions[key]
            history = self.sessions.get(session_id, deque())
            while history and history[0] <= now - 3600:
                history.popleft()
            prefix = "CHAT" if self.research else "SESSION"
            hourly = _limit(f"{prefix}_RPH", 120 if self.research else 30)
            minute = _limit(f"{prefix}_RPM", 15 if self.research else 5)
            if len(history) >= hourly or sum(t > now - 60 for t in history) >= minute:
                return False
            if self.research:
                while self.chat_requests and self.chat_requests[0] <= now - 60:
                    self.chat_requests.popleft()
                if len(self.chat_requests) >= _limit("CHAT_GLOBAL_RPM", 90):
                    return False
                self.chat_requests.append(now)
            history.append(now)
            self.sessions[session_id] = history
            return True

    def reserve(self, provider: str, tokens: int) -> Reservation | None:
        with self.lock:
            now = self.clock()
            if now < self.cooldowns.get(provider, 0):
                return None
            day = self.attempts.setdefault(provider, deque())
            while day and day[0].started <= now - 86400:
                day.popleft()
            minute = [entry for entry in day if entry.started > now - 60]
            prefix = provider.upper()
            rpd, tpm = (90, 7000) if provider == "groq" else (100, 10000)
            if (len(minute) >= _limit(f"{prefix}_RPM", 5)
                    or len(day) >= _limit(f"{prefix}_RPD", rpd)
                    or tokens + sum(r.tokens for r in minute) > _limit(f"{prefix}_TPM", tpm)
                    or tokens + sum(r.tokens for r in day) > _limit(f"{prefix}_TPD", 100000)):
                return None
            entry = Reservation(now, tokens)
            day.append(entry)
            return entry

    def reconcile(self, entry: Reservation, tokens: int) -> None:
        with self.lock:
            entry.tokens = tokens

    def cooldown(self, provider: str, header: str | None) -> None:
        with self.lock:
            until = self.clock() + retry_seconds(header)
            self.cooldowns[provider] = max(until, self.cooldowns.get(provider, 0))


RESEARCH_LIMITS = RateLimits(research=True)
