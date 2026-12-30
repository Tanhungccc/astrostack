#!/usr/bin/env python3
"""Code ratchet: freeze existing file LOC and `except Exception:` baselines; cap new files."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = Path(__file__).resolve().with_name("code_ratchet_baseline.json")
DEFAULT_NEW_FILE_MAX_LOC = 400
SCAN_ROOTS = ("src", "rust/astrostack_core_rs/src")
SKIP_DIRS = {"__pycache__", "target", ".rust-anything", "astrostack.egg-info"}


def _iter_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for rel in SCAN_ROOTS:
        base = root / rel
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in {".py", ".rs"}:
                continue
            if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in p.parts):
                continue
            files.append(p)
    return files


def _count_python_excepts(text: str, path: Path) -> tuple[int, int]:
    tree = ast.parse(text, filename=str(path))
    broad = 0
    bare = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            bare += 1
            broad += 1
        elif isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}:
            broad += 1
        elif isinstance(node.type, ast.Tuple) and any(
            isinstance(el, ast.Name) and el.id in {"Exception", "BaseException"} for el in node.type.elts
        ):
            broad += 1
    return broad, bare


def measure_repo(root: Path = ROOT) -> dict[str, dict[str, int]]:
    metrics: dict[str, dict[str, int]] = {}
    for p in _iter_source_files(root):
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        loc = len(text.splitlines())
        broad, bare = _count_python_excepts(text, p) if p.suffix == ".py" else (0, 0)
        metrics[rel] = {"loc": loc, "except_exception": broad, "bare_except": bare}
    return metrics


def check_ratchet(baseline: dict, current: dict[str, dict[str, int]]) -> list[str]:
    max_new_loc = int(baseline.get("new_file_max_loc", DEFAULT_NEW_FILE_MAX_LOC))
    locked: dict[str, dict[str, int]] = baseline.get("files", {})
    violations: list[str] = []
    for rel, cur in current.items():
        if cur["bare_except"] > 0:
            violations.append(f"{rel}: bare `except:` forbidden ({cur['bare_except']})")
        if rel in locked:
            lim = locked[rel]
            if cur["loc"] > lim["loc"]:
                violations.append(f"{rel}: LOC grew {lim['loc']} -> {cur['loc']}")
            if cur["except_exception"] > lim["except_exception"]:
                violations.append(
                    f"{rel}: `except Exception` grew {lim['except_exception']} -> {cur['except_exception']}"
                )
        else:
            if cur["loc"] > max_new_loc:
                violations.append(f"{rel}: new file LOC {cur['loc']} > cap {max_new_loc}")
            if cur["except_exception"] > 0:
                violations.append(
                    f"{rel}: new file has {cur['except_exception']} `except Exception:` (must use typed exceptions)"
                )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--write-baseline", action="store_true", help="Record current metrics as baseline")
    args = parser.parse_args(argv)

    current = measure_repo(ROOT)
    if args.write_baseline:
        payload = {
            "new_file_max_loc": DEFAULT_NEW_FILE_MAX_LOC,
            "scan_roots": list(SCAN_ROOTS),
            "totals": {
                "files": len(current),
                "loc": sum(v["loc"] for v in current.values()),
                "except_exception": sum(v["except_exception"] for v in current.values()),
            },
            "files": current,
        }
        tmp = args.baseline.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(args.baseline)
        print(
            f"Wrote baseline: {payload['totals']['files']} files, "
            f"{payload['totals']['loc']} LOC, {payload['totals']['except_exception']} except Exception"
        )
        return 0

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    violations = check_ratchet(baseline, current)
    if violations:
        print(f"RATCHET FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    tot = baseline.get("totals", {})
    print(
        f"RATCHET OK: {len(current)} files checked "
        f"(baseline lock: {tot.get('files', '?')} files, {tot.get('loc', '?')} LOC, "
        f"{tot.get('except_exception', '?')} except Exception)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
