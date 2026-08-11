"""Refresh the vendored EdgeFEM contract fixture from an EdgeFEM checkout.

Usage:
    python scripts/refresh_edgefem_fixture.py /path/to/EdgeFEM/python

Requires an environment where that checkout's `edgefem` package (and its
`pyedgefem` binding) imports. The fixture is producer-owned: regenerate it
here only when EdgeFEM bumps `edgefem.contract.FIXTURE_REVISION`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "edgefem"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    edgefem_python = Path(sys.argv[1]).resolve()
    subprocess.run(
        [sys.executable, "-m", "edgefem.contract", str(DEST)],
        cwd=edgefem_python,
        check=True,
    )
    print(f"refreshed {DEST}")


if __name__ == "__main__":
    main()
