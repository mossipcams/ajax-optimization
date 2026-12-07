import subprocess
import sys
from pathlib import Path

import attribution
import no_comments

CHECKS = Path(__file__).parent


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_python_comment_is_flagged(tmp_path):
    path = write(tmp_path, "a.py", "x = 1\n# note\ny = 2\n")
    assert no_comments.violations(path) == [(2, "comment")]


def test_python_shebang_on_line_one_is_allowed(tmp_path):
    path = write(tmp_path, "a.py", "#!/usr/bin/env python3\nx = 1\n")
    assert no_comments.violations(path) == []


def test_python_shebang_elsewhere_is_flagged(tmp_path):
    path = write(tmp_path, "a.py", "x = 1\n#!/usr/bin/env python3\n")
    assert no_comments.violations(path) == [(2, "comment")]


def test_python_module_docstring_is_flagged(tmp_path):
    path = write(tmp_path, "a.py", '"""Module doc."""\nx = 1\n')
    assert no_comments.violations(path) == [(1, "docstring")]


def test_python_class_and_function_docstrings_are_flagged(tmp_path):
    text = 'class A:\n    """Class doc."""\n\n    def f(self):\n        """Method doc."""\n        return 1\n'
    path = write(tmp_path, "a.py", text)
    assert no_comments.violations(path) == [(2, "docstring"), (5, "docstring")]


def test_python_non_leading_string_is_not_a_docstring(tmp_path):
    path = write(tmp_path, "a.py", 'def f():\n    x = 1\n    "not a doc"\n    return x\n')
    assert no_comments.violations(path) == []


def test_python_hash_inside_string_is_not_a_comment(tmp_path):
    path = write(tmp_path, "a.py", 'x = "# not a comment"\ny = "#!"\n')
    assert no_comments.violations(path) == []


def test_shell_full_line_comment_is_flagged(tmp_path):
    path = write(tmp_path, "a.sh", "#!/bin/sh\n# note\necho hi\n")
    assert no_comments.violations(path) == [(2, "comment")]


def test_shell_trailing_comment_is_flagged(tmp_path):
    path = write(tmp_path, "a.sh", "#!/bin/sh\necho hi # note\n")
    assert no_comments.violations(path) == [(2, "comment")]


def test_shell_shebang_on_line_one_is_allowed(tmp_path):
    path = write(tmp_path, "a.sh", "#!/usr/bin/env bash\necho hi\n")
    assert no_comments.violations(path) == []


def test_shell_positional_and_length_hashes_are_not_flagged(tmp_path):
    text = '#!/bin/bash\necho "$#" ${#x} $# ${#arr[@]}\n'
    path = write(tmp_path, "a.sh", text)
    assert no_comments.violations(path) == []


def test_shell_quoted_hash_is_not_flagged(tmp_path):
    text = "#!/bin/bash\necho \"# not a comment\" '# nor this'\necho \\# escaped\n"
    path = write(tmp_path, "a.sh", text)
    assert no_comments.violations(path) == []


def test_shell_hash_inside_word_is_not_flagged(tmp_path):
    path = write(tmp_path, "a.sh", "#!/bin/bash\necho a#b\n")
    assert no_comments.violations(path) == []


def test_shell_heredoc_body_is_not_flagged(tmp_path):
    text = "#!/bin/bash\ncat <<'EOF'\n# not a comment\nEOF\necho done\n"
    path = write(tmp_path, "a.sh", text)
    assert no_comments.violations(path) == []


def test_shell_multiline_double_quote_is_not_flagged(tmp_path):
    text = '#!/bin/bash\necho "first\n# still quoted"\n'
    path = write(tmp_path, "a.sh", text)
    assert no_comments.violations(path) == []


def test_other_file_types_are_ignored(tmp_path):
    path = write(tmp_path, "notes.md", "# Heading\n")
    assert no_comments.violations(path) == []


def test_no_comments_cli_exit_codes(tmp_path):
    bad = write(tmp_path, "bad.py", "x = 1  # note\n")
    good = write(tmp_path, "good.py", "x = 1\n")
    script = str(CHECKS / "no_comments.py")
    failed = subprocess.run([sys.executable, script, bad, good], capture_output=True, text=True)
    passed = subprocess.run([sys.executable, script, good], capture_output=True, text=True)
    assert failed.returncode == 1
    assert f"{bad}:1: comment" in failed.stdout
    assert passed.returncode == 0


def test_attribution_flags_co_authored_by_case_insensitive():
    assert attribution.find_violations("feat: x\n\nco-authored-BY: Someone <a@b>\n") == [
        (3, "co-authored-BY: Someone <a@b>")
    ]


def test_attribution_flags_tool_attribution_lines():
    text = "feat: x\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)\n"
    assert [number for number, _ in attribution.find_violations(text)] == [3]
    assert attribution.find_violations("generated with Claude Code\n") != []


def test_attribution_ignores_mid_sentence_mentions():
    text = "docs: reject Co-Authored-By: trailers\n\nWe block lines that say Generated with Claude Code.\n"
    assert attribution.find_violations(text) == []


def test_attribution_flags_indented_trailer_at_line_start():
    assert attribution.find_violations("feat: x\n\n   Co-Authored-By: Someone <a@b>\n") == [
        (3, "Co-Authored-By: Someone <a@b>")
    ]


def test_attribution_passes_clean_message():
    assert attribution.find_violations("feat: x\n\nbody describing the change\n") == []


def test_attribution_commit_msg_file_mode(tmp_path):
    bad = write(tmp_path, "COMMIT_EDITMSG_BAD", "feat: x\n\nCo-Authored-By: Someone <a@b>\n")
    good = write(tmp_path, "COMMIT_EDITMSG_OK", "feat: x\n\nbody\n")
    script = str(CHECKS / "attribution.py")
    failed = subprocess.run([sys.executable, script, bad], capture_output=True, text=True)
    passed = subprocess.run([sys.executable, script, good], capture_output=True, text=True)
    assert failed.returncode == 1
    assert "Co-Authored-By" in failed.stdout
    assert passed.returncode == 0


def test_attribution_stdin_mode_for_pr_body(tmp_path):
    script = str(CHECKS / "attribution.py")
    failed = subprocess.run(
        [sys.executable, script, "--stdin"],
        input="Summary\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)\n",
        capture_output=True,
        text=True,
    )
    passed = subprocess.run(
        [sys.executable, script, "--stdin"], input="Summary only\n", capture_output=True, text=True
    )
    assert failed.returncode == 1
    assert passed.returncode == 0


def test_attribution_range_mode_checks_every_commit(tmp_path):
    repo = str(tmp_path)
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, *identity, "commit", "-q", "--allow-empty", "-m", "base"], check=True)
    subprocess.run(["git", "-C", repo, *identity, "commit", "-q", "--allow-empty", "-m", "feat: ok"], check=True)
    subprocess.run(["git", "-C", repo, *identity, "commit", "-q", "--allow-empty", "-m", "feat: y\n\nCo-Authored-By: Someone <a@b>"], check=True)
    script = str(CHECKS / "attribution.py")
    failed = subprocess.run(
        [sys.executable, script, "--range", "HEAD~1..HEAD"], cwd=repo, capture_output=True, text=True
    )
    clean = subprocess.run(
        [sys.executable, script, "--range", "HEAD~2..HEAD~1"], cwd=repo, capture_output=True, text=True
    )
    assert failed.returncode == 1
    assert "Co-Authored-By" in failed.stdout
    assert clean.returncode == 0
