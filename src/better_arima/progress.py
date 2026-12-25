"""Terminal progress and a machine-readable, atomic status file."""

import json
import os
import sys
import time
from pathlib import Path


class Progress:
    def __init__(self, root=None, quiet=False):
        self.start = time.monotonic()
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(exist_ok=True, parents=True)
        self.quiet = quiet
        self.name = ""
        self.last = -100
        self.total = 0
        self.value = 0

    def show(self, name, i=0, n=1, msg="", force=False):
        now = time.monotonic()
        if self.name != name or (not i and self.value):
            self.name = name
            self.st = now
            self.last = -100
        self.value = i
        self.total = n
        if (
            not force
            and i < n
            and now - self.last < (0.25 if sys.stderr.isatty() else 3)
        ):
            return
        self.last = now
        p = i / max(n, 1)
        elapsed = now - self.st
        eta = (n - i) * elapsed / i if i else None
        d = {
            "stage": name,
            "done": int(i),
            "total": int(n),
            "elapsed_s": round(now - self.start, 2),
            "stage_eta_s": None if eta is None else round(eta, 1),
            "updated_unix": time.time(),
            "message": msg,
        }
        if self.root:
            tmp = self.root / "status.tmp"
            tmp.write_text(
                json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for retry in range(6):
                try:
                    os.replace(tmp, self.root / "status.json")
                    break
                except PermissionError:
                    if retry == 5:
                        raise
                    time.sleep(0.02 * (1 + retry))
        if not self.quiet:
            width = 18
            bar = "#" * int(width * p) + "-" * (width - int(width * p))
            left = "?" if eta is None else f"{eta:.0f}s"
            line = f"{name} [{bar}] {p:6.1%} {i}/{n} | {now - self.start:.1f}s | ETA etape {left} {msg}"
            tty = sys.stderr.isatty()
            print(
                ("\r" if tty else "") + line.ljust(110) if tty else line,
                file=sys.stderr,
                end="\n" if i == n or not tty else "",
                flush=True,
            )

    def track(self, seq, title):
        n = len(seq)
        self.show(title, 0, n)
        for i, x in enumerate(seq):
            yield x
            self.show(title, i + 1, n)
