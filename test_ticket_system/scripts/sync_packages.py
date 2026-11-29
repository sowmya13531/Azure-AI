"""
sync_packages.py
================
Copies the shared packages into durable-app/ so they ship with the Function App.

WHY THIS EXISTS
---------------
Azure Functions deploys ONE folder: the one containing host.json. Anything
outside durable-app/ does not travel to Azure.

But agents/, tools/, services/, prompts/, output/ and schemas/ deliberately live at the
repo root, because the architecture should be visible and testable without the
Functions host.

Those two facts conflict. This script resolves it - run it right before you
deploy.

LOCALLY you do NOT need this. durable-app/function_app.py looks for the packages
in two places:

    durable-app/<pkg>/     <- the copies this script makes (used in Azure)
    ../<pkg>/              <- the real source (used when you run func start)

Run:
    python scripts/sync_packages.py            copy them into durable-app/
    python scripts/sync_packages.py --clean    remove the copies
    python scripts/sync_packages.py --check    report whether they are current
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_ROOT = ROOT / "durable-app"

# Everything the function app imports. Keep in step with the imports at the top
# of durable-app/function_app.py.
PACKAGES = ["agents", "tools", "services", "prompts", "output", "schemas"]

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")


def clean() -> int:
    removed = 0
    for name in PACKAGES:
        target = TARGET_ROOT / name
        if target.exists():
            shutil.rmtree(target)
            print(f"  removed durable-app/{name}/")
            removed += 1
    print(f"removed {removed} package copy(ies)" if removed else "nothing to remove")
    return 0


def check() -> int:
    problems = []
    for name in PACKAGES:
        source, target = ROOT / name, TARGET_ROOT / name
        if not target.exists():
            problems.append(f"{name}: not copied")
            continue
        comparison = filecmp.dircmp(source, target, ignore=["__pycache__"])
        differences = comparison.left_only + comparison.right_only + comparison.diff_files
        if differences:
            problems.append(f"{name}: differs ({', '.join(sorted(differences))})")

    if problems:
        print("OUT OF DATE:")
        for problem in problems:
            print(f"  {problem}")
        print("\nRun: python scripts/sync_packages.py")
        return 1

    print(f"IN SYNC - all {len(PACKAGES)} package(s) match: {', '.join(PACKAGES)}")
    return 0


def sync() -> int:
    missing = [name for name in PACKAGES if not (ROOT / name).exists()]
    if missing:
        print(f"ERROR: source package(s) not found: {', '.join(missing)}")
        return 1

    for name in PACKAGES:
        source, target = ROOT / name, TARGET_ROOT / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target, ignore=IGNORE)
        modules = sorted(p.name for p in target.glob("*.py"))
        print(f"  {name:10} -> durable-app/{name}/  ({len(modules)} modules)")

    print()
    print("durable-app/ is now self-contained and ready to deploy.")
    print("These are GENERATED copies. Never edit them - edit the source packages")
    print("and re-run this script. They are gitignored for that reason.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync shared packages into the function app.")
    parser.add_argument("--clean", action="store_true", help="Remove the copies")
    parser.add_argument("--check", action="store_true", help="Report whether the copies are current")
    args = parser.parse_args()

    if args.clean:
        return clean()
    if args.check:
        return check()
    return sync()


if __name__ == "__main__":
    sys.exit(main())
