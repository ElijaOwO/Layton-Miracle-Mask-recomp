"""Entry point of the recompiler that does not rely on PYTHONPATH.

  python tools/recomp_main.py gen --in code_decomp.bin --out build ...

An isolated (embedded) Python ignores PYTHONPATH, so this file puts its own
folder (tools/) on sys.path before importing the `recomp` package.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recomp.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
