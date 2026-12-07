import argparse
import re
import subprocess
import sys

PATTERNS = (
    re.compile(r"^\s*co-authored-by:", re.IGNORECASE),
    re.compile(r"^\s*generated with \[?claude", re.IGNORECASE),
    re.compile(r"^\s*🤖\s*generated with", re.IGNORECASE),
)


def find_violations(text):
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        if any(pattern.search(line) for pattern in PATTERNS):
            hits.append((number, line.strip()))
    return hits


def range_messages(rev):
    output = subprocess.run(
        ["git", "log", "--format=%H%x1f%B%x1e", rev],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    for record in output.split("\x1e"):
        if record.strip():
            sha, _, body = record.partition("\x1f")
            yield f"commit {sha.strip()[:12]}", body


def file_messages(paths):
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            yield path, handle.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reject AI tool attribution in commit messages and PR text.")
    parser.add_argument("files", nargs="*", help="commit message files (commit-msg hook mode)")
    parser.add_argument("--range", dest="rev", help="check every commit in a git revision range")
    parser.add_argument("--stdin", action="store_true", help="check text read from stdin")
    args = parser.parse_args(argv)
    if args.rev:
        try:
            messages = list(range_messages(args.rev))
        except subprocess.CalledProcessError as error:
            print(error.stderr.strip(), file=sys.stderr)
            return 2
    elif args.stdin:
        messages = [("stdin", sys.stdin.buffer.read().decode("utf-8"))]
    elif args.files:
        messages = list(file_messages(args.files))
    else:
        parser.error("give commit message files, --range REV, or --stdin")
    failed = False
    for label, text in messages:
        for number, line in find_violations(text):
            print(f"{label}:{number}: attribution not allowed: {line}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
