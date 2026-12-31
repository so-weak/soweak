"""soweak stays light: nothing to install with it, and little to load."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

#: Slow to load and needed only by some features, which import them when used.
#: Not ``subprocess``: on Linux, the ``uuid`` module of Python 3.10 loads it.
HEAVY = {"asyncio", "sqlite3", "ssl", "statistics", "urllib.request"}


def _loaded_by(statement: str) -> set[str]:
    """The modules that ``statement`` loads in a fresh interpreter."""
    code = (
        f"import json, sys; sys.path.insert(0, {str(ROOT)!r}); before = set(sys.modules); "
        f"{statement}; print(json.dumps(sorted(set(sys.modules) - before)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    return set(json.loads(out.stdout))


def test_import_loads_no_third_party_package():
    packages = {name.partition(".")[0] for name in _loaded_by("import soweak")}
    assert packages - set(sys.stdlib_module_names) - {"soweak"} == set()


def test_import_leaves_heavy_modules_until_they_are_used():
    assert _loaded_by("import soweak") & HEAVY == set()


def test_the_package_requires_no_other_package():
    assert re.search(r"^dependencies = \[\]$", (ROOT / "pyproject.toml").read_text(), re.M)
