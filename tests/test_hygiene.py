"""Tracked text must not contain machine paths, personal handles or AI-attribution strings."""

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "machine path": r"/Users/|/home/(?!runner)[a-z]|/private/tmp|/data\d+/|C:\\Users",
    "personal handle": r"rogeriojorge|rjorge",
    "AI attribution": r"(?i)Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT(?:[0-9]+)?\b|OpenAI|Gemini|Codex|Copilot",
}
EXEMPT = {"tests/test_cli_run.py"}  # asserts the absence of a machine path
HANDLE_OK = {"CITATION.cff", "LICENSE", "pyproject.toml", ".zenodo.json"}


def _tracked():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    return [p for p in out.split("\0") if p and p not in EXEMPT and p != Path(__file__).relative_to(ROOT).as_posix()]


def test_tracked_text_is_clean():
    bad = []
    for rel in _tracked():
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        text = re.sub(r"github\.com/rogeriojorge|github\.com/uwplasma", "", text)
        for name, pattern in PATTERNS.items():
            if name == "personal handle" and rel.rsplit("/", 1)[-1] in HANDLE_OK:
                continue
            for m in re.finditer(pattern, text):
                bad.append(f"{rel}: {name}: {m.group(0)}")
    assert not bad, "\n".join(bad[:20])


BANNED_PROSE = re.compile(
    r"\b(?:flagship|headline|ecosystem|landscape|robust|production-ready|additionally|"
    r"moreover|furthermore|not just|worth noting|leverage|utilize)\b|—", re.IGNORECASE,
)


def test_documentation_prose_is_clean():
    bad = []
    for rel in _tracked():
        path = Path(rel)
        if rel == "README.md" or (path.parts[0] == "docs" and path.suffix == ".md"):
            prose = (ROOT / path).read_text(encoding="utf-8")
        elif path.parts[:2] == ("src", "drbx") and path.suffix == ".py":
            module = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            definitions = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            prose = "\n".join(doc for node in ast.walk(module) if isinstance(node, definitions)
                              if (doc := ast.get_docstring(node)))
        else:
            continue
        prose = re.sub(r"\brobust\s*=", "=", prose)
        bad.extend(f"{rel}: {match.group()}" for match in BANNED_PROSE.finditer(prose))
    assert not bad, "\n".join(bad[:20])
