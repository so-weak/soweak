"""Fail if the wheel in dist/ is too big or needs another package.

    python .github/check_wheel.py dist

soweak is a library that people add to an application: it stays small and brings
nothing else along. Raise the limit only on purpose.
"""

import sys
import zipfile
from email.parser import Parser
from pathlib import Path

MAX_BYTES = 300 * 1024


def problems(wheel: Path) -> list[str]:
    found = []
    size = wheel.stat().st_size
    print(f"{wheel.name}: {size / 1024:.0f} KB (limit {MAX_BYTES // 1024} KB)")
    if size > MAX_BYTES:
        found.append(f"{wheel.name} is larger than {MAX_BYTES // 1024} KB")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = next(n for n in names if n.endswith(".dist-info/METADATA"))
        headers = Parser().parsestr(archive.read(metadata).decode("utf-8"))
    for requirement in headers.get_all("Requires-Dist") or []:
        if "extra ==" not in requirement:
            found.append(f"{wheel.name} requires {requirement}")
    for name in names:
        if not name.startswith(("soweak/", "soweak-")):
            found.append(f"{wheel.name} contains {name}, which is not part of the package")
    return found


if __name__ == "__main__":
    wheels = sorted(Path(sys.argv[1]).glob("*.whl"))
    errors = [p for wheel in wheels for p in problems(wheel)] if wheels else ["no wheel found"]
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    sys.exit(1 if errors else 0)
