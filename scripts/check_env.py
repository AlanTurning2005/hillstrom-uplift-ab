"""Check Python version and import status/versions of packages in requirements.txt."""

from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"

IMPORT_NAME_MAP: dict[str, str] = {
    "scikit-learn": "sklearn",
    "scikit-uplift": "sklift",
    "uplift-ab": "uplift_ab",
}

DEFAULT_PACKAGES: list[str] = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "lightgbm",
    "duckdb",
    "matplotlib",
    "pytest",
    "scikit-uplift",
]


def parse_requirements(path: Path) -> list[str]:
    """Extract package names from a pip requirements file."""
    if not path.exists():
        return list(DEFAULT_PACKAGES)
    packages: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        pkg = line.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
        if pkg:
            packages.append(pkg)
    return packages


def main() -> int:
    """Print Python version and check imports for all required packages."""
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    packages = parse_requirements(REQUIREMENTS_PATH)
    packages.append("uplift-ab")

    has_error = False
    for pkg in packages:
        module_name = IMPORT_NAME_MAP.get(pkg, pkg.replace("-", "_"))
        try:
            mod = importlib.import_module(module_name)
            try:
                version = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                version = getattr(mod, "__version__", "unknown")
            print(f"OK   {pkg}=={version}")
        except Exception as exc:  # noqa: BLE001
            has_error = True
            print(f"FAIL {pkg} (import {module_name}): {type(exc).__name__}: {exc}")

    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
