import ast
import io
import re
import sys
import tokenize

HEREDOC = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def is_docstring(node):
    if not node.body:
        return False
    first = node.body[0]
    return (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )


def python_violations(source, path):
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        if token.start[0] == 1 and token.string.startswith("#!"):
            continue
        found.append((token.start[0], "comment"))
    for node in ast.walk(ast.parse(source, path)):
        if isinstance(node, DOCSTRING_OWNERS) and is_docstring(node):
            found.append((node.body[0].lineno, "docstring"))
    return found


def scan_shell_line(line, quote, heredocs):
    i = 0
    while i < len(line):
        char = line[i]
        if quote == "'":
            if char == "'":
                quote = None
        elif char == "\\":
            i += 1
        elif quote == '"':
            if char == '"':
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "#" and (i == 0 or line[i - 1] in " \t;&|()"):
            return quote, True
        elif line.startswith("<<", i) and not line.startswith("<<<", i):
            match = HEREDOC.match(line, i)
            if match:
                heredocs.append((match.group(3), match.group(1) == "-"))
                i = match.end()
                continue
        i += 1
    return quote, False


def shell_violations(source):
    found = []
    quote = None
    heredocs = []
    for number, line in enumerate(source.splitlines(), 1):
        if heredocs:
            word, strip_tabs = heredocs[0]
            if (line.lstrip("\t") if strip_tabs else line) == word:
                heredocs.pop(0)
            continue
        if number == 1 and line.startswith("#!"):
            continue
        quote, commented = scan_shell_line(line, quote, heredocs)
        if commented:
            found.append((number, "comment"))
    return found


def violations(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    if path.endswith(".py"):
        return python_violations(source, path)
    if path.endswith(".sh"):
        return shell_violations(source)
    return []


def main(paths):
    failed = False
    for path in paths:
        for number, kind in violations(path):
            print(f"{path}:{number}: {kind} not allowed (no-comments rule)")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
