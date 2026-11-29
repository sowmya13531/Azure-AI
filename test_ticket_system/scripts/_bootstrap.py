"""
scripts._bootstrap
==================
Makes the repo root importable so every script can reach the shared packages:
agents, tools, services, prompts and output.

Without this, running `python scripts/test_search.py` puts scripts/ on
sys.path - not the repo root - and those packages are invisible.

Import this FIRST in any script:

    import _bootstrap  # noqa: F401
    from tools import knowledge_search
    from agents import triage_agent
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
