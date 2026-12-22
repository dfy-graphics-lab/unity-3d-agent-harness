"""Unit and CLI tests for unity_3d_agent_harness.scope_guard."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from unity_3d_agent_harness import scope_guard


def _write(root: Path, rel: str, content: bytes = b"v1") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


def test_snapshot_and_pinned_verify_pass_then_detect_drift(tmp_path: Path) -> None:
    repo = tmp_path / "unity_proj"
    _write(repo, "Assets/Characters/hair.mat", b"shader=lilToon")
    _write(repo, "Assets/Characters/rig.prefab", b"bones=64")
    snap_path = tmp_path / "entry.json"

    snap = scope_guard.snapshot(root=repo, out=snap_path, target=["Assets/Characters"])
    assert snap["ok"] is True
    assert snap["total_files"] == 2
    pin = snap["snapshot_sha256"]

    ok_res = scope_guard.verify(snapshot_path=snap_path, expected_snapshot_sha256=pin, check_roster=True)
    assert ok_res["ok"] is True
    assert ok_res["modified_count"] == 0

    # Mutate a tracked file and add an untracked extra file.
    _write(repo, "Assets/Characters/hair.mat", b"shader=lilToon-edited")
    _write(repo, "Assets/Characters/unexpected.tmp", b"drift")
    drift_res = scope_guard.verify(snapshot_path=snap_path, expected_snapshot_sha256=pin, check_roster=True)
    assert drift_res["ok"] is False
    assert drift_res["modified_count"] == 1
    assert drift_res["extra_count"] == 1

    # Explicitly allowing the edited file still catches the unexpected extra file.
    partial = scope_guard.verify(
        snapshot_path=snap_path,
        expected_snapshot_sha256=pin,
        allow_changed=["Assets/Characters/hair.mat"],
        check_roster=True,
    )
    assert partial["ok"] is False
    assert len(partial["allowed_changed"]) == 1
    assert partial["extra_count"] == 1


def test_verify_requires_pin_unless_diagnostic_explicit(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, "Assets/a.txt", b"hello")
    snap_path = tmp_path / "snap.json"
    scope_guard.snapshot(root=repo, out=snap_path, target=["Assets"])

    proc = subprocess.run(
        [sys.executable, "-m", "unity_3d_agent_harness.scope_guard", "verify", "--snapshot", str(snap_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    body = json.loads(proc.stdout)
    assert body["ok"] is False


def test_frozen_output_path_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, "Assets/a.txt", b"hello")
    (repo / "factory").mkdir(parents=True)
    frozen_out = repo / "factory" / "snap.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "unity_3d_agent_harness.scope_guard",
            "snapshot",
            "--root",
            str(repo),
            "--target",
            "Assets",
            "--out",
            str(frozen_out),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    assert not frozen_out.exists()
