#!/usr/bin/env python3
"""Bounded, TOCTOU-safe content-hash entry/exit scope guard for autonomous 3D work orders."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "dfy-graphics-lab/scope-guard/1"
DEFAULT_FILES = 4000
DEFAULT_BYTES = 6 * 1024**3
DEFAULT_WORKERS = min(8, os.cpu_count() or 4)
BANNED_CACHE_DIRS = frozenset(
    ".git node_modules library temp logs obj __pycache__ .venv venv .pytest_cache .vs localcache upmcache".split()
)
DEVICE = re.compile(r"^(con|prn|aux|nul|conin\$|conout\$|com[1-9]|lpt[1-9])(?:\.|$)", re.I)
ALIAS = re.compile(r"[a-zA-Z0-9_-]+")
HEX = re.compile(r"[0-9a-fA-F]{64}")
DEFAULT_FROZEN = re.compile(r"^(?:factory|vendor|frozen_assets)(?:/|$)", re.I)
DB_FROZEN = re.compile(r"(?:^|/)[^/]+\.(?:db\d*|sqlite[a-z0-9_-]*)(?:-(?:wal|shm|journal))?$", re.I)


class Policy(ValueError):
    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details


class Drift(ValueError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise Policy(msg)


def positive(v) -> bool:
    return type(v) is int and v > 0


def nonneg(v) -> bool:
    return type(v) is int and v >= 0


def load_frozen_pattern(freeze_config: Path | str | None) -> re.Pattern:
    if freeze_config is None:
        return DEFAULT_FROZEN
    raw = json.loads(Path(freeze_config).read_text(encoding="utf-8"))
    pats = raw.get("repoRelativePatterns", [])
    require(isinstance(pats, list) and all(isinstance(p, str) for p in pats), "invalid freeze config patterns")
    return re.compile("|".join(pats) or r"(?!)", re.I)


def syntax(raw: str, *, relative: bool = False) -> str:
    require(isinstance(raw, str) and raw.strip() and "\0" not in raw, "invalid empty or non-text path")
    s = raw.replace("\\", "/")
    require(not s.startswith(("//?/", "//./")), f"device namespace: {raw}")
    body = s[3:] if re.match(r"^[a-zA-Z]:/", s) else s
    require(not relative or (body == s and not s.startswith("/")), f"relative path required: {raw}")
    for c in body.split("/"):
        if c not in ("", "."):
            require(
                c != ".."
                and not re.search(r'[:*?"<>|\x00-\x1f]', c)
                and not c.endswith((" ", "."))
                and not DEVICE.match(c),
                f"invalid path component: {c!r}",
            )
    return s


def absolute(raw: str | os.PathLike, base: Path | None = None) -> Path:
    p = Path(syntax(os.fspath(raw)))
    require(not p.anchor or p.is_absolute(), f"ambiguous rooted path: {p}")
    return p if p.is_absolute() else (base or Path.cwd()) / p


def inspected(st: os.stat_result, path: Path | str) -> os.stat_result:
    require(
        not stat.S_ISLNK(st.st_mode)
        and not getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0),
        f"reparse point or symlink refused: {path}",
    )
    require(stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode), f"not a regular file or directory: {path}")
    return st


def checked_stat(p: Path) -> os.stat_result:
    for parent in reversed(p.parents):
        require(stat.S_ISDIR(inspected(os.lstat(parent), parent).st_mode), f"not a directory: {parent}")
    return inspected(os.lstat(p), p)


def no_cache(parts: tuple[str, ...]) -> None:
    for part in parts:
        require(part.casefold() not in BANNED_CACHE_DIRS, f"cache path rejected: {part}")


def is_frozen_output(p: Path, root: Path, frozen_re: re.Pattern) -> bool:
    if DB_FROZEN.search(p.as_posix().lower()):
        return True
    if p.is_relative_to(root):
        rel = p.relative_to(root).as_posix().casefold()
        if frozen_re.search(rel) or (rel.endswith(".meta") and frozen_re.search(rel[:-5])):
            return True
    return False


def top_prefixes(keys, sizes=None) -> list[dict]:
    counts: Counter = Counter()
    totals: Counter = Counter()
    for key in keys:
        prefix = key.rpartition("/")[0] or "."
        counts[prefix] += 1
        if sizes is not None:
            totals[prefix] += sizes[key]
    ranking = totals if sizes is not None else counts
    return [
        {"prefix": p, "files": counts[p], **({"bytes": totals[p]} if sizes is not None else {})}
        for p, _ in ranking.most_common(5)
    ]


class Inventory:
    def __init__(self, max_files: int, max_bytes: int):
        self.max_files = max_files
        self.max_bytes = max_bytes
        self.live: dict[str, tuple[Path, os.stat_result]] = {}
        self.spellings: dict[str, str] = {}
        self.skipped: set[str] = set()

    def add(self, key: str, path: Path, st: os.stat_result) -> None:
        prev = self.spellings.setdefault(key.casefold(), key)
        require(prev == key, f"case collision: {key} / {prev}")
        if key not in self.live:
            self.live[key] = (path, st)
            if len(self.live) > self.max_files:
                raise Policy(
                    f"file budget exceeded: {len(self.live)} > {self.max_files}",
                    top_prefixes=top_prefixes(self.live),
                )

    def byte_gate(self) -> int:
        sizes = {k: s.st_size for k, (_, s) in self.live.items()}
        total = sum(sizes.values())
        if total > self.max_bytes:
            raise Policy(
                f"live byte budget exceeded: {total} > {self.max_bytes}",
                live_total_bytes=total,
                top_prefixes=top_prefixes(sizes, sizes),
            )
        return total

    def walk(self, key: str, path: Path, st: os.stat_result, excludes: set[str]) -> set[str]:
        seen: set[str] = set()

        def visit(k: str, p: Path, info: os.stat_result) -> None:
            if stat.S_ISREG(info.st_mode):
                if k.casefold() not in excludes:
                    self.add(k, p, info)
                    seen.add(k)
                return
            inspected(os.lstat(p), p)
            with os.scandir(p) as children:
                for child in children:
                    name = child.name
                    ck = f"{k}/{name}"
                    if name.casefold() in BANNED_CACHE_DIRS:
                        self.skipped.add(ck)
                        continue
                    syntax(name, relative=True)
                    visit(ck, Path(child.path), inspected(child.stat(follow_symlinks=False), child.path))

        visit(key, path, st)
        return seen


def hash_file(path: Path, baseline_stat: os.stat_result) -> str:
    """TOCTOU-safe SHA-256 hashing verified against stat before, during, and after read."""
    sig = lambda s: (s.st_size, s.st_mtime_ns)
    before = checked_stat(path)
    if not stat.S_ISREG(before.st_mode) or sig(before) != sig(baseline_stat):
        raise Drift(f"TOCTOU before hash: {path}")
    digest = hashlib.sha256()
    with open(path, "rb", buffering=0) as src:
        opened = os.fstat(src.fileno())
        if not os.path.samestat(before, opened) or sig(opened) != sig(before):
            raise Drift(f"TOCTOU at open: {path}")
        left = before.st_size
        while left:
            block = src.read(min(left, 1024 * 1024))
            if not block:
                raise Drift(f"TOCTOU truncated: {path}")
            digest.update(block)
            left -= len(block)
        if src.read(1):
            raise Drift(f"TOCTOU grew: {path}")
    after = checked_stat(path)
    if not os.path.samestat(before, after) or sig(before) != sig(after):
        raise Drift(f"TOCTOU after hash: {path}")
    return digest.hexdigest()


def hash_inventory(inv: Inventory, workers: int) -> dict[str, str]:
    require(positive(workers) and workers <= 16, "workers must be in 1..16")
    keys = sorted(inv.live)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(keys, pool.map(lambda k: hash_file(*inv.live[k]), keys), strict=True))


def bind_target(root: Path, raw: str) -> tuple[str, Path]:
    s = syntax(raw, relative=True)
    sub = Path(s)
    no_cache(sub.parts)
    key = sub.as_posix()
    require(key not in ("", "."), f"umbrella root target refused: {raw}")
    p = root / sub
    return key, p


def snapshot(
    *,
    root: Path | str,
    out: Path | str,
    target: list[str] | tuple[str, ...] = (),
    exclude: list[str] | tuple[str, ...] = (),
    freeze_config: Path | str | None = None,
    max_files: int = DEFAULT_FILES,
    max_bytes: int = DEFAULT_BYTES,
    workers: int = DEFAULT_WORKERS,
) -> dict:
    require(bool(target), "provide at least one --target")
    require(positive(max_files) and positive(max_bytes), "budget limits must be positive integers")
    root_p = absolute(root)
    require(stat.S_ISDIR(checked_stat(root_p).st_mode), f"root is not a directory: {root_p}")
    root_p = root_p.resolve(strict=True)
    frozen_re = load_frozen_pattern(freeze_config)

    out_p = absolute(out)
    require(not is_frozen_output(out_p, root_p, frozen_re), f"frozen output refused: {out_p}")
    require(stat.S_ISDIR(checked_stat(out_p.parent).st_mode), f"output parent is not a directory: {out_p.parent}")
    out_resolved = out_p.parent.resolve(strict=True) / out_p.name
    require(not is_frozen_output(out_resolved, root_p, frozen_re), f"frozen output refused: {out_resolved}")

    inv = Inventory(max_files, max_bytes)
    excludes = [bind_target(root_p, e)[0] for e in exclude]
    skip = {e.casefold() for e in excludes}
    targets: list[str] = []
    prepared: list[tuple[str, Path, os.stat_result]] = []
    for t in target:
        k, p = bind_target(root_p, t)
        st = checked_stat(p)
        real = p.resolve(strict=True)
        require(real.is_relative_to(root_p), f"target escapes root: {k}")
        require(not out_resolved.is_relative_to(real), f"output inside target scope: {out_resolved}")
        targets.append(k)
        prepared.append((k, p, st))

    try:
        inspected(os.lstat(out_resolved), out_resolved)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(f"output exists: {out_resolved}")

    for k, p, st in prepared:
        inv.walk(k, p, st, skip)
    require(bool(inv.live), "empty file scope")
    total_bytes = inv.byte_gate()
    hashes = hash_inventory(inv, workers)
    files = {
        k: {"bytes": inv.live[k][1].st_size, "mtime_ns": inv.live[k][1].st_mtime_ns, "sha256": sha}
        for k, sha in hashes.items()
    }
    doc = {
        "schema": SCHEMA,
        "root": str(root_p),
        "targets": targets,
        "excludes": excludes,
        "skipped_cache_dirs": sorted(inv.skipped),
        "files": files,
        "total_files": len(hashes),
        "total_bytes": total_bytes,
        "budget": {"max_files": max_files, "max_bytes": max_bytes},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    data = (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with out_resolved.open("xb") as fh:
        fh.write(data)
    return {
        "ok": True,
        "snapshot_sha256": hashlib.sha256(data).hexdigest(),
        "total_files": len(hashes),
        "total_bytes": total_bytes,
    }


def verify(
    *,
    snapshot_path: Path | str,
    expected_snapshot_sha256: str | None = None,
    allow_unpinned_diagnostic: bool = False,
    root: Path | str | None = None,
    allow_changed: list[str] | tuple[str, ...] = (),
    check_roster: bool = False,
    workers: int = DEFAULT_WORKERS,
) -> dict:
    if expected_snapshot_sha256 is None:
        require(
            allow_unpinned_diagnostic is True,
            "verify requires --expected-snapshot-sha256 unless --allow-unpinned-diagnostic is explicit",
        )
    else:
        require(not allow_unpinned_diagnostic, "--expected-snapshot-sha256 conflicts with --allow-unpinned-diagnostic")
        require(bool(HEX.fullmatch(expected_snapshot_sha256)), "expected a 64-hex snapshot SHA-256")

    snap_p = absolute(snapshot_path)
    require(stat.S_ISREG(checked_stat(snap_p).st_mode), f"not a snapshot file: {snap_p}")
    data = snap_p.read_bytes()
    pin = hashlib.sha256(data).hexdigest()
    report: dict = {"snapshot_sha256": pin, "unpinned_diagnostic": bool(allow_unpinned_diagnostic)}
    if expected_snapshot_sha256 is not None and pin != expected_snapshot_sha256.lower():
        return {**report, "ok": False, "error": "snapshot SHA-256 mismatch"}

    doc = json.loads(data)
    require(isinstance(doc, dict) and doc.get("schema") == SCHEMA, "not a valid scope_guard snapshot")
    root_p = absolute(doc["root"] if root is None else root).resolve(strict=True)
    budget = doc["budget"]
    inv = Inventory(budget["max_files"], budget["max_bytes"])
    allowed = {bind_target(root_p, a)[0].casefold() for a in allow_changed}
    skip = {bind_target(root_p, e)[0].casefold() for e in doc.get("excludes", ())}

    baseline: dict[str, tuple[Path, str, int]] = {}
    for k, meta in doc["files"].items():
        bk, p = bind_target(root_p, k)
        baseline[bk] = (p, meta["sha256"].lower(), meta["bytes"])

    missing: list[str] = []
    for k, (p, _, _) in baseline.items():
        try:
            st = checked_stat(p)
        except FileNotFoundError:
            missing.append(k)
            continue
        require(stat.S_ISREG(st.st_mode), f"not a regular file: {p}")
        inv.add(k, p, st)

    live_bytes = inv.byte_gate()
    tracked = set(inv.live)
    if check_roster:
        for t in doc["targets"]:
            tk, tp = bind_target(root_p, t)
            if tp.exists():
                inv.walk(tk, tp, checked_stat(tp), skip)
    extra = sorted(set(inv.live) - tracked)
    for k in extra:
        del inv.live[k]

    hashes = hash_inventory(inv, workers)
    modified: list[dict] = []
    accepted: list[dict] = []
    for k, sha in hashes.items():
        _, old_sha, old_size = baseline[k]
        if old_sha == sha and old_size == inv.live[k][1].st_size:
            continue
        bucket = accepted if k.casefold() in allowed else modified
        bucket.append({"path": k, "entry_sha256": old_sha, "live_sha256": sha})

    ok = not (missing or modified or extra)
    return {
        **report,
        "ok": ok,
        "checked": len(baseline),
        "passed": len(hashes) - len(modified) - len(accepted),
        "missing_count": len(missing),
        "modified_count": len(modified),
        "extra_count": len(extra),
        "allowed_changed": accepted[:20],
        "missing": missing[:20],
        "modified": modified[:20],
        "extra": extra[:20],
        "total_bytes": doc["total_bytes"],
        "live_total_bytes": live_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    snap = sub.add_parser("snapshot")
    snap.add_argument("--root", required=True)
    snap.add_argument("--out", required=True)
    snap.add_argument("--target", action="append", default=[])
    snap.add_argument("--exclude", action="append", default=[])
    snap.add_argument("--freeze-config")
    snap.add_argument("--max-files", type=int, default=DEFAULT_FILES)
    snap.add_argument("--max-bytes", type=int, default=DEFAULT_BYTES)
    snap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    chk = sub.add_parser("verify", allow_abbrev=False)
    chk.add_argument("--snapshot", dest="snapshot_path", required=True)
    chk.add_argument("--expected-snapshot-sha256")
    chk.add_argument("--allow-unpinned-diagnostic", action="store_true")
    chk.add_argument("--root")
    chk.add_argument("--allow-changed", action="append", default=[])
    chk.add_argument("--check-roster", action="store_true")
    chk.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    args = vars(parser.parse_args(argv))
    cmd = args.pop("cmd")
    start = time.perf_counter()
    try:
        report = snapshot(**args) if cmd == "snapshot" else verify(**args)
        code = 0 if report["ok"] else 1
    except Policy as exc:
        report, code = {"ok": False, "error": str(exc), **exc.details}, 2
    except (ValueError, OSError, KeyError, TypeError) as exc:
        report, code = {"ok": False, "error": str(exc)}, 1
    print(json.dumps({**report, "cmd": cmd, "elapsed_ms": round((time.perf_counter() - start) * 1000)}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
