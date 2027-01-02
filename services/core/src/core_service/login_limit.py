"""Wrong passwords per account. Caddy limits logins per address, but a whole class shares the
address of its school, so that limit alone is either too low for them or too high for a thief.

In memory: core is one process (spec section 4), and a restart only forgets one minute.
"""

import time
from collections import defaultdict, deque
from collections.abc import Callable

ATTEMPTS = 5
WINDOW = 60.0  # seconds
SWEEP_AT = 10_000  # accounts


class LoginLimit:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._tries: defaultdict[str, deque[float]] = defaultdict(deque)

    def _recent(self, account: str, now: float) -> deque[float]:
        tries = self._tries[account]
        while tries and tries[0] <= now - WINDOW:
            tries.popleft()
        return tries

    def take(self, account: str) -> float:
        """Count an attempt, before the password is checked: many at once cannot slip through.
        Returns 0, or the seconds to wait when the attempt is refused."""
        now = self._clock()
        if len(self._tries) >= SWEEP_AT:
            for name in [n for n in self._tries if not self._recent(n, now)]:
                del self._tries[name]
        tries = self._recent(account, now)
        if len(tries) >= ATTEMPTS:
            return tries[0] + WINDOW - now
        tries.append(now)
        return 0.0

    def give_back(self, account: str) -> None:
        """The password was right: only wrong ones count."""
        if tries := self._tries.get(account):
            tries.pop()
        if not tries:
            self._tries.pop(account, None)
