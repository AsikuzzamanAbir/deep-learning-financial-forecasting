"""Tiny logger: prints to console AND appends to a log file (logs are evidence for the report)."""
import platform
import sys
from datetime import datetime


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self(f"# {datetime.now().isoformat(timespec='seconds')} | python {sys.version.split()[0]} | {platform.node()}")
        self(f"# command: python {' '.join(sys.argv)}")

    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()
