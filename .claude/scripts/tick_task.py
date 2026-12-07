"""Tick an Obsidian Tasks line in an agent-plan report, and verify it.

Usage:
    python .claude/scripts/tick_task.py <report.md> <tag>      # tag: agent-review | agent-implement
    python .claude/scripts/tick_task.py --check <folder>       # list half-ticked lines, change nothing

Ticking changes `- [ ]` to `- [x]` and puts ` ✅ YYYY-MM-DD` (today) at the end of the line in
one write, then reads the file back and fails unless exactly that line is ticked. A line that
already has a ✅ date but is still `- [ ]` (half-ticked) is repaired and keeps its date. Line endings and all other
lines stay unchanged. Exit code 0 = ticked (or already ticked), 1 = error.
"""

import datetime
import pathlib
import re
import sys

DONE = re.compile(r"\s*✅ \d{4}-\d{2}-\d{2}\s*$")


def _split(line: str) -> tuple[str, str]:
    body = line.rstrip("\r\n")
    return body, line[len(body):]


def _is_task(body: str, tag: str) -> bool:
    return "#task" in body.split() and f"#{tag}" in body.split()


def tick(path: pathlib.Path, tag: str) -> int:
    tag = tag.lstrip("#")
    lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    open_idx = [i for i, l in enumerate(lines)
                if _is_task(_split(l)[0], tag) and re.match(r"^\s*- \[ \] ", l)]
    done_idx = [i for i, l in enumerate(lines)
                if _is_task(_split(l)[0], tag) and re.match(r"^\s*- \[[xX]\] ", l)]
    if not open_idx:
        if done_idx:
            print(f"already ticked: {path}")
            return 0
        print(f"ERROR: no '#{tag}' task line in {path}")
        return 1
    if len(open_idx) > 1:
        print(f"ERROR: {len(open_idx)} open '#{tag}' task lines in {path}; tick by hand")
        return 1
    i = open_idx[0]
    body, end = _split(lines[i])
    body = body.replace("- [ ] ", "- [x] ", 1)
    if not DONE.search(body):  # a half-ticked line keeps its existing done date
        body = body.rstrip() + f" ✅ {datetime.date.today():%Y-%m-%d}"
    lines[i] = body + end
    path.write_bytes("".join(lines).encode("utf-8"))
    # verify
    check, _ = _split(path.read_bytes().decode("utf-8").splitlines(keepends=True)[i])
    if not (re.match(r"^\s*- \[x\] ", check) and DONE.search(check)):
        print(f"ERROR: verification failed for line {i + 1} in {path}")
        return 1
    print(f"ticked line {i + 1}: {check.strip()}")
    return 0


def check(folder: pathlib.Path) -> int:
    hits = 0
    for f in sorted(folder.rglob("*.md")):
        for n, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.match(r"^\s*- \[ \] ", l) and "#task" in l and DONE.search(l):
                print(f"{f}:{n}: {l.strip()[:100]}")
                hits += 1
    print(f"{hits} half-ticked line(s)")
    return 0


if __name__ == "__main__":
    # Windows pipes default to cp1252, which cannot print the ✅ in the task lines
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        sys.exit(check(pathlib.Path(sys.argv[2])))
    if len(sys.argv) == 3:
        sys.exit(tick(pathlib.Path(sys.argv[1]), sys.argv[2]))
    print(__doc__)
    sys.exit(1)
