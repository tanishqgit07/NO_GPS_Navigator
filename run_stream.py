"""Start the live stream server: ``python run_stream.py --ssl [--model models/speed_q.npz]``.

Equivalent to ``python -m abraxas stream ...``. Run one worker, no reload (the session lives in memory).
"""

from __future__ import annotations

import sys

from abraxas.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["stream", *sys.argv[1:]]))
