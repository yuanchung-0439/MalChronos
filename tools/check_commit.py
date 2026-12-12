"""Validate a local commit message or each non-merge commit in a Git range."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

HEADER = re.compile(
    r"(?:feat|fix|docs|test|refactor|perf|build|ci|chore|style|revert)"
    r"\([a-z][a-z0-9]*(?:-[a-z0-9]+)*\)!?: \S(?:.*\S)?"
)


def validate(message):
    lines = message.splitlines()
    title = lines[0] if lines else ""
    if not HEADER.fullmatch(title):
        return "Expected type(scope): summary, e.g. fix(data): sort timestamps in UTC"
    if len(title) > 72 or title.endswith((".", "。")):
        return "Use at most 72 characters and omit the final period"
    if len(lines) > 1 and lines[1].strip():
        return "Leave a blank line between the title and body"
    return None


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path)
    source.add_argument("--range", dest="revisions")
    args = parser.parse_args()
    if args.file:
        if Path(git("rev-parse", "--git-path", "MERGE_HEAD").strip()).exists():
            return 0
        with args.file.open() as stream:
            clean = subprocess.check_output(
                ["git", "stripspace", "--strip-comments"], stdin=stream, text=True
            )
        messages = [("commit", clean)]
    else:
        if not re.fullmatch(r"[0-9a-f]{40}\.\.[0-9a-f]{40}", args.revisions):
            parser.error("Use two full commit hashes separated by ..")
        hashes = git("rev-list", "--no-merges", args.revisions).splitlines()
        messages = [(sha[:10], git("show", "-s", "--format=%B", sha)) for sha in hashes]
    errors = 0
    for label, message in messages:
        error = validate(message)
        if error:
            print(f"{label}: {error}", file=sys.stderr)
            errors += 1
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
