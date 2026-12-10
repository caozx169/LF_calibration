"""Tests for branch-usable flags on errata_check.py and doc_state_check.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.calibration_validation import doc_state_check, errata_check


def _setup_mini_docs_repo(root: Path) -> None:
    (root / "docs/calibration/experiments").mkdir(parents=True, exist_ok=True)
    (root / "scripts/tools").mkdir(parents=True, exist_ok=True)
    (root / "docs/calibration/README.md").write_text(
        "# Calibration\nLatest: [E01](experiments/20260101_e01.md)\n",
        encoding="utf-8",
    )
    (root / "docs/calibration/experiments/README.md").write_text(
        "| ID | Date | Report |\n|---|---|---|\n| E01 | 2026-01-01 | [E01](20260101_e01.md) |\n",
        encoding="utf-8",
    )
    (root / "docs/calibration/experiments/20260101_e01.md").write_text(
        "# E01\nClean report.\n",
        encoding="utf-8",
    )
    (root / "docs/calibration/STATE.md").write_text(
        "# State\n\n最后核对：2026-01-01\n",
        encoding="utf-8",
    )


def test_doc_state_check_state_board_limits(tmp_path: Path, monkeypatch, capsys) -> None:
    _setup_mini_docs_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert doc_state_check.main([]) == 0

    state = tmp_path / "docs/calibration/STATE.md"
    state.write_text("# State\n\n最后核对：2026-01-01\n" + "- line\n" * doc_state_check.STATE_MAX_LINES,
                     encoding="utf-8")
    capsys.readouterr()
    assert doc_state_check.main([]) == 1
    assert "STATE.md" in capsys.readouterr().out

    state.unlink()
    assert doc_state_check.main([]) == 1


def test_errata_check_external_config_flag_and_env(tmp_path: Path, monkeypatch) -> None:
    _setup_mini_docs_repo(tmp_path)
    ext_yaml = tmp_path / "external_errata.yaml"
    ext_yaml.write_text(
        "scan:\n"
        "  - {root: docs/calibration, glob: '**/*.md'}\n"
        "  - {root: scripts, glob: '**/*.py'}\n"
        "exclude:\n"
        "  - docs/calibration/errata.md\n"
        "entries:\n"
        "  - id: ER-99\n"
        "    title: forbidden test phrase\n"
        "    patterns:\n"
        "      - 'forbidden_phrase_xyz'\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    assert errata_check.main(["--config", str(ext_yaml)]) == 0

    # Cited with ER-99 is allowed.
    bad_py = tmp_path / "scripts/tools/sample.py"
    bad_py.write_text("# forbidden_phrase_xyz (ER-99)\n", encoding="utf-8")
    assert errata_check.main(["--config", str(ext_yaml)]) == 0

    # Uncited hit fails.
    bad_py.write_text("x = 'forbidden_phrase_xyz'\n", encoding="utf-8")
    assert errata_check.main(["--config", str(ext_yaml)]) == 1

    # Env var LF_ERRATA_YAML works when --config is omitted.
    monkeypatch.setenv("LF_ERRATA_YAML", str(ext_yaml))
    assert errata_check.main([]) == 1


def test_doc_state_check_baseline_subset_and_new_error(tmp_path: Path, monkeypatch, capsys) -> None:
    _setup_mini_docs_repo(tmp_path)
    # Create an unlisted report -> 1 baseline error.
    (tmp_path / "docs/calibration/experiments/20260102_unlisted.md").write_text("# E02\n", encoding="utf-8")
    (tmp_path / "docs/calibration/experiments/20260103_second.md").write_text("# E03\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    baseline_path = tmp_path / "baseline.json"
    # Default behavior without --baseline-json returns 1 and dumps errors.
    rc = doc_state_check.main(["--dump-errors", str(baseline_path)])
    assert rc == 1
    dumped = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert dumped["error_count"] == 2

    # Exact match passes with --baseline-json.
    assert doc_state_check.main(["--baseline-json", str(baseline_path)]) == 0

    # Strict subset (fixing one pre-existing error) also passes.
    (tmp_path / "docs/calibration/experiments/20260103_second.md").unlink()
    assert doc_state_check.main(["--baseline-json", str(baseline_path)]) == 0

    # Adding a NEW error fails and prints only the new error.
    (tmp_path / "docs/calibration/experiments/20260104_new_regression.md").write_text("# E04\n", encoding="utf-8")
    capsys.readouterr()
    rc_new = doc_state_check.main(["--baseline-json", str(baseline_path)])
    out = capsys.readouterr().out
    assert rc_new == 1
    assert "20260104_new_regression.md" in out
    assert "20260102_unlisted.md" not in out
