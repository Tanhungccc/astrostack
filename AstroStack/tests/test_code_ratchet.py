"""Contract tests for scripts/check_code_ratchet.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_code_ratchet.py"
_SPEC = importlib.util.spec_from_file_location("check_code_ratchet", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_repo_passes_locked_baseline() -> None:
    assert _MOD.main([]) == 0


def test_ratchet_rejects_loc_and_except_growth_and_oversized_new_file() -> None:
    baseline = {
        "new_file_max_loc": 400,
        "files": {
            "src/astrostack/sample.py": {"loc": 100, "except_exception": 2, "bare_except": 0},
        },
    }
    current = {
        "src/astrostack/sample.py": {"loc": 101, "except_exception": 3, "bare_except": 0},
        "src/astrostack/new_big.py": {"loc": 401, "except_exception": 1, "bare_except": 1},
    }
    violations = _MOD.check_ratchet(baseline, current)
    joined = "\n".join(violations)
    assert "LOC grew 100 -> 101" in joined
    assert "`except Exception` grew 2 -> 3" in joined
    assert "new file LOC 401 > cap 400" in joined
    assert "bare `except:` forbidden" in joined
    assert "new file has 1 `except Exception:`" in joined
