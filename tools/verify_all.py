#!/usr/bin/env python3
"""Unified verification gate and lightweight pre-commit installer for SilverCityGambler.

Modes:
  - Default (full local gate):
      1. git diff --check AND git diff --cached --check
      2. node --check scarlet_gambit/gui/web/app.js
      3. Fast AST static guards (DETACHED_PROCESS / -X utf8 subprocess checks)
      4. tools/check_hygiene.py --check-history
      5. Isolated per-file test import check (with PYTHONPATH stripped)
      6. unittest discover -s tests -v (runs ONCE)
  - --fast (pre-commit / quick check):
      1. git diff --cached --check
      2. node --check scarlet_gambit/gui/web/app.js
      3. Fast AST static guards
      4. tools/check_hygiene.py (working tree + data contracts only; no history scan)
  - --ci (GitHub Actions single-entry gate):
      1. git diff --check <base>...HEAD (or HEAD~1..HEAD when available)
      2. Steps 2-6 of full mode (each runs ONCE)
  - --install-hook [--force]:
      Install a portable .git/hooks/pre-commit running `tools/verify_all.py --fast`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS_REL = Path("scarlet_gambit") / "gui" / "web" / "app.js"
HOOK_MARKER = "# Managed by SilverCityGambler verify_all.py (--install-hook)"
DETACHED_PROCESS_BIT = 0x00000008
_DETACHED_HEX_RE = re.compile(r"^0x0{4,}8$", re.IGNORECASE)

_PY3_CHECK = "import sys; raise SystemExit(0 if sys.version_info >= (3,) else 1)"

PRE_COMMIT_HOOK_SCRIPT = f"""#!/usr/bin/env sh
{HOOK_MARKER}
set -eu

if [ -n "${{PYTHON:-}}" ] && "$PYTHON" -c "{_PY3_CHECK}" >/dev/null 2>&1; then
  exec "$PYTHON" -X utf8 tools/verify_all.py --fast
elif command -v python >/dev/null 2>&1 && python -c "{_PY3_CHECK}" >/dev/null 2>&1; then
  exec python -X utf8 tools/verify_all.py --fast
elif command -v py >/dev/null 2>&1 && py -3 -c "{_PY3_CHECK}" >/dev/null 2>&1; then
  exec py -3 -X utf8 tools/verify_all.py --fast
elif command -v python3 >/dev/null 2>&1 && python3 -c "{_PY3_CHECK}" >/dev/null 2>&1; then
  exec python3 -X utf8 tools/verify_all.py --fast
else
  echo "pre-commit: Python 3 interpreter not found on PATH (set PYTHON=... or install Python 3)." >&2
  exit 1
fi
"""


def _iter_python_files(base_dir: Path) -> list[Path]:
    if not base_dir.is_dir():
        return []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in {"__pycache__", ".git", "tmp", ".venv", "venv"})
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                out.append(Path(dirpath) / fn)
    return out


def _is_sys_executable(node: ast.expr) -> bool:
    if isinstance(node, ast.Attribute):
        return isinstance(node.value, ast.Name) and node.value.id == "sys" and node.attr == "executable"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "str"
        and len(node.args) == 1
        and not node.keywords
    ):
        return _is_sys_executable(node.args[0])
    return False


def _has_utf8_flag(elts: list[ast.expr]) -> bool:
    """Return True iff interpreter options before script/`-c`/`-m`/`--` enable UTF-8 mode."""
    idx = 0
    while idx < len(elts):
        elt = elts[idx]
        if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
            return False
        val = elt.value
        if val in ("-c", "-m", "--", "-") or not val.startswith("-"):
            return False
        if val.startswith("-X") and len(val) > 2:
            if val[2:].lower() in {"utf8", "utf8=1"}:
                return True
            idx += 1
            continue
        if val == "-X":
            if idx + 1 >= len(elts):
                return False
            nxt = elts[idx + 1]
            if (
                isinstance(nxt, ast.Constant)
                and isinstance(nxt.value, str)
                and nxt.value.lower() in {"utf8", "utf8=1"}
            ):
                return True
            idx += 2
            continue
        if val == "-W":
            idx += 2
            continue
        idx += 1
    return False


def _flatten_bitor(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _flatten_bitor(node.left) + _flatten_bitor(node.right)
    return [node]


def _eval_int_const(node: ast.AST) -> int | None:
    """Evaluate a pure constant integer expression (bit shifts/ops) or return None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp):
        val = _eval_int_const(node.operand)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.Invert):
            return ~val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_int_const(node.left)
        right = _eval_int_const(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.BitOr):
            return left | right
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitXor):
            return left ^ right
        if isinstance(node.op, ast.LShift) and 0 <= right <= 64:
            return left << right
        if isinstance(node.op, ast.RShift) and 0 <= right <= 64:
            return left >> right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
    return None


def _expr_sets_detached_bit(expr: ast.AST) -> bool:
    """Return True iff a creationflags expression sets DETACHED_PROCESS bit (0x00000008)."""
    const_val = _eval_int_const(expr)
    if const_val is not None:
        return bool(const_val & DETACHED_PROCESS_BIT)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _expr_sets_detached_bit(expr.left) or _expr_sets_detached_bit(expr.right)
    if isinstance(expr, ast.IfExp):
        return _expr_sets_detached_bit(expr.body) or _expr_sets_detached_bit(expr.orelse)
    return False


def _is_creationflags_target(target: ast.AST) -> bool:
    if isinstance(target, ast.Name) and target.id == "creationflags":
        return True
    if (
        isinstance(target, ast.Subscript)
        and isinstance(target.slice, ast.Constant)
        and target.slice.value == "creationflags"
    ):
        return True
    return False


def _check_production_detached_process(tree: ast.AST, rel: str, source: str) -> list[str]:
    issues: list[str] = []
    seen: set[tuple[int, str]] = set()

    def record(lineno: int, detail: str) -> None:
        key = (lineno, detail)
        if key not in seen:
            seen.add(key)
            issues.append(f"[STATIC:DETACHED_PROCESS] {rel}:{lineno} {detail}")

    def check_creationflags_expr(expr: ast.AST, fallback_lineno: int) -> None:
        if _expr_sets_detached_bit(expr):
            record(
                getattr(expr, "lineno", fallback_lineno),
                "creationflags must not set DETACHED_PROCESS bit (0x00000008)",
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "DETACHED_PROCESS":
            record(node.lineno, "DETACHED_PROCESS attribute is forbidden in production code")
        elif isinstance(node, ast.Name) and node.id == "DETACHED_PROCESS":
            record(node.lineno, "DETACHED_PROCESS name reference is forbidden in production code")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "DETACHED_PROCESS":
                    record(node.lineno, "importing DETACHED_PROCESS is forbidden in production code")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "DETACHED_PROCESS"
        ):
            record(node.lineno, "getattr(..., 'DETACHED_PROCESS') is forbidden in production code")
        elif isinstance(node, ast.keyword) and node.arg == "creationflags":
            check_creationflags_expr(node.value, node.lineno)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "creationflags" and v is not None:
                    check_creationflags_expr(v, getattr(k, "lineno", node.lineno))
        elif isinstance(node, ast.Assign):
            if any(_is_creationflags_target(t) for t in node.targets):
                check_creationflags_expr(node.value, node.lineno)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None and _is_creationflags_target(node.target):
                check_creationflags_expr(node.value, node.lineno)
        elif isinstance(node, ast.AugAssign):
            if _is_creationflags_target(node.target):
                check_creationflags_expr(node.value, node.lineno)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            for operand in _flatten_bitor(node):
                if isinstance(operand, ast.Constant) and type(operand.value) is int and operand.value == DETACHED_PROCESS_BIT:
                    seg = (ast.get_source_segment(source, operand) or "").strip()
                    if _DETACHED_HEX_RE.match(seg):
                        record(
                            getattr(operand, "lineno", node.lineno),
                            "BitOr with literal 0x00000008 (DETACHED_PROCESS) is forbidden in production code",
                        )

    return issues


def _check_sys_executable_utf8(tree: ast.AST, rel: str) -> list[str]:
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and _is_sys_executable(node.elts[0]):
            if not _has_utf8_flag(node.elts[1:]):
                issues.append(
                    f"[STATIC:UTF8_SUBPROCESS] {rel}:{node.lineno} "
                    "command starting with sys.executable must include '-X', 'utf8' before '-c'/'-m'/script"
                )
    return issues


def check_static_guards(repo_root: Path = REPO_ROOT) -> list[str]:
    """Run fast AST static guards across production code, tests, and tools."""
    issues: list[str] = []

    for path in _iter_python_files(repo_root / "scarlet_gambit"):
        rel = path.relative_to(repo_root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
        except (OSError, SyntaxError) as exc:
            issues.append(f"[STATIC:PARSE] {rel}: {exc}")
            continue
        issues.extend(_check_production_detached_process(tree, rel, source))

    for subdir in ("tests", "tools"):
        for path in _iter_python_files(repo_root / subdir):
            rel = path.relative_to(repo_root).as_posix()
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=rel)
            except (OSError, SyntaxError) as exc:
                issues.append(f"[STATIC:PARSE] {rel}: {exc}")
                continue
            issues.extend(_check_sys_executable_utf8(tree, rel))

    return issues


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _format_proc_output(label: str, proc: subprocess.CompletedProcess[str]) -> str:
    combined = "\n".join(part.strip() for part in (proc.stdout, proc.stderr) if part and part.strip())
    if proc.returncode == 0:
        return f"[PASS] {label}"
    if combined:
        return f"[FAIL] {label} (exit {proc.returncode}):\n{combined}"
    return f"[FAIL] {label} (exit {proc.returncode})"


def _check_git_diff_local(repo_root: Path, *, staged_only: bool) -> tuple[bool, list[str]]:
    logs: list[str] = []
    checks = [["git", "diff", "--cached", "--check"]]
    if not staged_only:
        checks.insert(0, ["git", "diff", "--check"])
    ok = True
    for cmd in checks:
        label = " ".join(cmd)
        proc = _run_cmd(cmd, cwd=repo_root)
        logs.append(_format_proc_output(label, proc))
        if proc.returncode != 0:
            ok = False
    return ok, logs


def _check_git_diff_ci(repo_root: Path) -> tuple[bool, list[str]]:
    base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()
    if base_ref:
        remote_ref = f"origin/{base_ref}"
        if _run_cmd(["git", "rev-parse", "--verify", "--quiet", remote_ref], cwd=repo_root).returncode == 0:
            diff_range = f"{remote_ref}...HEAD"
            proc = _run_cmd(["git", "diff", "--check", diff_range], cwd=repo_root)
            return proc.returncode == 0, [_format_proc_output(f"git diff --check {diff_range}", proc)]

    if _run_cmd(["git", "rev-parse", "--verify", "--quiet", "HEAD~1"], cwd=repo_root).returncode == 0:
        proc = _run_cmd(["git", "diff", "--check", "HEAD~1..HEAD"], cwd=repo_root)
        return proc.returncode == 0, [_format_proc_output("git diff --check HEAD~1..HEAD", proc)]

    return True, ["[INFO] git diff --check skipped (no base ref or HEAD~1 in repository)."]


def check_js_syntax(repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    js_path = repo_root / APP_JS_REL
    if not js_path.is_file():
        return False, f"[FAIL] node --check: missing expected frontend file {APP_JS_REL.as_posix()}"

    node_exe = shutil.which("node")
    if not node_exe:
        return (
            False,
            "[FAIL] node --check: 'node' executable was not found on PATH. "
            "Install Node.js (18+) and ensure 'node' is on PATH to validate scarlet_gambit/gui/web/app.js.",
        )

    proc = _run_cmd([node_exe, "--check", str(js_path)], cwd=repo_root)
    return proc.returncode == 0, _format_proc_output(f"node --check {APP_JS_REL.as_posix()}", proc)


def _run_hygiene(repo_root: Path, *, check_history: bool) -> tuple[bool, str]:
    hygiene_script = repo_root / "tools" / "check_hygiene.py"
    if not hygiene_script.is_file():
        hygiene_script = REPO_ROOT / "tools" / "check_hygiene.py"

    cmd = [sys.executable, "-X", "utf8", str(hygiene_script)]
    if repo_root.resolve() != REPO_ROOT.resolve():
        cmd.extend(["--repo-root", str(repo_root)])
    if check_history:
        cmd.append("--check-history")

    label = "check_hygiene.py --check-history" if check_history else "check_hygiene.py (tree + contracts)"
    proc = _run_cmd(cmd, cwd=repo_root)
    return proc.returncode == 0, _format_proc_output(label, proc)


def run_isolated_test_imports(repo_root: Path = REPO_ROOT) -> tuple[bool, list[str]]:
    tests_dir = repo_root / "tests"
    test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
    if not test_files:
        return True, ["[INFO] No tests/test_*.py files found for isolated import check."]

    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}

    def _import_one(test_file: Path) -> tuple[str, subprocess.CompletedProcess[str]]:
        mod = f"tests.{test_file.stem}"
        proc = _run_cmd(
            [sys.executable, "-X", "utf8", "-c", f"import {mod}"],
            cwd=repo_root,
            env=clean_env,
        )
        return mod, proc

    failures: list[str] = []
    max_workers = max(1, min(4, len(test_files)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for mod, proc in pool.map(_import_one, test_files):
            if proc.returncode != 0:
                failures.append(_format_proc_output(f"isolated import {mod}", proc))

    if failures:
        return False, failures
    return True, [f"[PASS] isolated test imports ({len(test_files)} modules, PYTHONPATH stripped)"]


def _run_unittest_suite(repo_root: Path) -> tuple[bool, str]:
    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    cmd = [sys.executable, "-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-v"]
    proc = _run_cmd(cmd, cwd=repo_root, env=clean_env, capture=False)
    if proc.returncode == 0:
        return True, "[PASS] unittest discover -s tests -v"
    return False, f"[FAIL] unittest discover -s tests -v (exit {proc.returncode})"


def _resolve_pre_commit_hook_path(repo_root: Path) -> Path | None:
    top_proc = _run_cmd(["git", "rev-parse", "--show-toplevel"], cwd=repo_root)
    if top_proc.returncode == 0 and top_proc.stdout.strip():
        top_path = Path(top_proc.stdout.strip()).resolve()
        try:
            same_root = top_path.samefile(repo_root.resolve())
        except OSError:
            same_root = os.path.normcase(str(top_path)) == os.path.normcase(str(repo_root.resolve()))
        if not same_root:
            return None
        proc = _run_cmd(["git", "rev-parse", "--git-path", "hooks/pre-commit"], cwd=repo_root)
        if proc.returncode == 0 and proc.stdout.strip():
            raw = Path(proc.stdout.strip())
            return raw if raw.is_absolute() else (repo_root / raw).resolve()
    git_dir = repo_root / ".git"
    if git_dir.is_dir():
        return git_dir / "hooks" / "pre-commit"
    return None


def install_pre_commit_hook(repo_root: Path = REPO_ROOT, *, force: bool = False) -> tuple[bool, str]:
    hook_path = _resolve_pre_commit_hook_path(repo_root)
    if hook_path is None:
        return False, f"[FAIL] --install-hook: {repo_root} is not a Git repository."

    if hook_path.exists():
        try:
            existing = hook_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            return False, f"[FAIL] --install-hook: cannot read existing hook {hook_path}: {exc}"
        if HOOK_MARKER not in existing and not force:
            return (
                False,
                f"[FAIL] --install-hook: existing non-managed hook found at {hook_path}. "
                "Re-run with --force to overwrite it.",
            )

    hook_path.parent.mkdir(parents=True, exist_ok=True)
    with hook_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(PRE_COMMIT_HOOK_SCRIPT)
    try:
        current_mode = hook_path.stat().st_mode
        hook_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass
    return True, f"[PASS] Installed lightweight pre-commit hook at {hook_path}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified verification gate (local full, --fast pre-commit, --ci, --install-hook)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--fast",
        action="store_true",
        help="Run fast pre-commit checks only (staged diff, JS syntax, AST guards, working-tree hygiene).",
    )
    mode_group.add_argument(
        "--ci",
        action="store_true",
        help="Run full CI gate (commit-range diff check, JS syntax, AST guards, history hygiene, isolated imports, unittest).",
    )
    mode_group.add_argument(
        "--install-hook",
        action="store_true",
        help="Install portable .git/hooks/pre-commit hook invoking `tools/verify_all.py --fast`.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing unrelated .git/hooks/pre-commit hook when used with --install-hook.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Target repository root (defaults to this repository).",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    if args.install_hook:
        ok, msg = install_pre_commit_hook(repo_root, force=args.force)
        print(msg)
        return 0 if ok else 1

    t0 = time.perf_counter()
    failed = False

    # 1. Git diff whitespace/conflict check
    if args.ci:
        ok, logs = _check_git_diff_ci(repo_root)
    elif args.fast:
        ok, logs = _check_git_diff_local(repo_root, staged_only=True)
    else:
        ok, logs = _check_git_diff_local(repo_root, staged_only=False)
    for line in logs:
        print(line)
    if not ok:
        failed = True

    # 2. Frontend JS syntax check
    ok, msg = check_js_syntax(repo_root)
    print(msg)
    if not ok:
        failed = True

    # 3. Fast AST static guards
    guard_issues = check_static_guards(repo_root)
    if guard_issues:
        print(f"[FAIL] AST static guards ({len(guard_issues)} issue(s)):")
        for issue in guard_issues:
            print(f"  - {issue}")
        failed = True
    else:
        print("[PASS] AST static guards")

    # 4. Hygiene & data-contract gate
    ok, msg = _run_hygiene(repo_root, check_history=not args.fast)
    print(msg)
    if not ok:
        failed = True

    if not args.fast:
        # 5. Isolated per-file test import check
        ok, logs = run_isolated_test_imports(repo_root)
        for line in logs:
            print(line, flush=True)
        if not ok:
            failed = True

        # 6. Full unittest suite (runs ONCE)
        ok, msg = _run_unittest_suite(repo_root)
        print(msg, flush=True)
        if not ok:
            failed = True

    elapsed = time.perf_counter() - t0
    mode_name = "fast" if args.fast else ("ci" if args.ci else "full")
    if failed:
        print(f"VERIFY_ALL ({mode_name}) FAILED in {elapsed:.2f}s.")
        return 1
    print(f"VERIFY_ALL ({mode_name}) PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
