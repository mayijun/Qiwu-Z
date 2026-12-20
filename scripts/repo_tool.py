#!/usr/bin/env python3
"""Unified, dependency-free navigation and hygiene checks for JEPA math + experiment docs.

Domains:
  math  status / find / get / route / lean / check
  exp   status / find / get / route / check
  audit token/size audit of default entry and index docs

Examples:
  repo_tool.py math find 谱势 小batch
  repo_tool.py math route 2.2.10.2
  repo_tool.py exp find C676 --full-text
  repo_tool.py exp route C676
  repo_tool.py audit --top 15
  repo_tool.py --json math check | jq ...
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# Shared patterns / constants
# ---------------------------------------------------------------------------

DOCS = ("active", "dev", "archive")
SECTION_ANCHOR_RE = re.compile(r'<a id="sec-([^"]+)"></a>')
INDEX_LINK_RE = re.compile(
    r"\[§([^\]]+)\]\((active|dev|archive)\.md#sec-([^)]+)\)"
)
MATH_LINK_RE = re.compile(r"(?:math/)?(active|dev|archive)\.md#sec-([A-Za-z0-9_.-]+)")
SEC_TOKEN_RE = re.compile(r"§\s*([0-9]+(?:\.[0-9A-Za-z_-]+)*)")
LEAN_MODULE_RE = re.compile(r"\bLeanMath\.[A-Za-z0-9_.]+\b")
LEAN_PATH_RE = re.compile(r"((?:LeanMath/)?[A-Za-z0-9_./-]+\.lean)")
CODE_PATH_RE = re.compile(
    r"(?<![\w.-])((?:model|training|inference|dev|tests)/[A-Za-z0-9_./-]+\.py)"
)
ABS_CODE_PATH_RE = re.compile(
    r"file://(/[^)#\s]+?/(?:model|training|inference|dev|tests)/"
    r"[A-Za-z0-9_./-]+\.py)"
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PIPE_SPLIT_RE = re.compile(r"(?<!\\)\|")
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
REF_DEF_LINE_RE = re.compile(r"^\[([^\]]+)\]:\s*(\S+)\s*$")
BACKTICK_RE = re.compile(r"`([^`]+)`")
CID_LABEL_RE = re.compile(r"^\s*[Cc](\d+[A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s*$")
CID_HINT_RE = re.compile(r"(?:^|_)c(\d+[a-z0-9]*)(?:-|$)", re.I)
DOC_ORDER = {"active": 0, "dev": 1, "archive": 2}
KNOWN_VERDICTS = (
    "compatibility_smoke_pass_short_followup",
    "negative_or_mechanical_fail",
    "bounded_linear_insufficient",
    "attention_cover_only",
    "source_content_fail",
    "semantic_fail",
    "inconclusive",
    "no_effect",
    "negative",
    "PASS",
    "FAIL",
    "待运行",
)
TOOL_PATH = "scripts/repo_tool.py"
SEPARATOR_ROW_RE = re.compile(r"^\|?[\s:|-]+\|?$")
AUDIT_GROUPS = (
    (
        "math_entry",
        ("math.md", "math/current-contract.md"),
    ),
    (
        "math_index",
        (
            "math/section-index.md",
            "math/function-index/README.md",
            "math/function-index/*.md",
        ),
    ),
    (
        "exp_entry",
        (
            "Experiments.md",
            "docs/experiments/current-status.md",
            "docs/experiments/findings.md",
            "docs/experiments/closed-directions.md",
            "docs/experiments/hypotheses.md",
        ),
    ),
    (
        "exp_index",
        (
            "docs/experiments/experiment-index/README.md",
            "docs/experiments/experiment-index/*.md",
        ),
    ),
)
AUDIT_VOLUMES = (
    ("math_volume", ("math/active.md", "math/dev.md", "math/archive.md")),
)
CLAIM_COLUMNS = (
    "claim_id",
    "section",
    "status",
    "lean",
    "code",
    "tests",
    "premises",
)
CLAIM_STATUS_DOCS = {
    "verified": "active",
    "partial": "active",
    "measured": "active",
    "assumed": "active",
    "dev": "dev",
    "archived": "archive",
}
CLAIM_SECTION_RE = re.compile(r"^(active|dev|archive)#sec-([A-Za-z0-9_.-]+)$")
CLAIM_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
CLAIM_TAG_RE = re.compile(r"math-claim:\s*([A-Za-z0-9_.-]+)")
LEAN_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable)\s+)*"
    r"(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)"
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Section:
    sec: str
    doc: str
    line: int
    end_line: int = 0
    title: str = ""
    status: str = ""


@dataclass
class Direction:
    slug: str
    title: str
    focus: str
    declared_count: int
    path: str


@dataclass
class Row:
    direction: str
    page: str
    line: int
    date: str
    label: str
    href: str
    target: str
    key: str
    cid: str
    title: str
    status: str
    verdict: str
    other: str
    placeholder: bool


@dataclass
class Experiment:
    key: str
    cid: str
    date: str
    title: str
    status: str
    verdict: str
    directions: list[str]
    readme: str
    placeholder: bool
    rows: list[Row] = field(repr=False, default_factory=list)
    indexed: bool = True


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def fold_text(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def find_tool(name: str) -> str | None:
    override = os.environ.get(f"JEPA_{name.upper()}")
    return shutil.which(override or name)


def python_cmd() -> str:
    return os.environ.get("JEPA_PYTHON") or (
        "python3" if shutil.which("python3") else "python"
    )


def rg_enabled(args: argparse.Namespace) -> bool:
    if getattr(args, "no_rg", False) or os.environ.get("JEPA_NO_RG"):
        return False
    return find_tool("rg") is not None


def run_jq(payload: object, expr: str) -> int:
    jq = find_tool("jq")
    if not jq:
        print("jq not found; falling back to raw JSON output", file=sys.stderr)
        print_json(payload)
        return 0
    proc = subprocess.run(
        [jq, "-r", expr],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        return proc.returncode
    sys.stdout.write(proc.stdout)
    if proc.stdout and not proc.stdout.endswith("\n"):
        sys.stdout.write("\n")
    return 0


def emit_json(payload: object, args: argparse.Namespace) -> int:
    expr = getattr(args, "jq", None)
    if expr:
        return run_jq(payload, expr)
    print_json(payload)
    return 0


def rg_json_matches(
    paths: list[str],
    terms: list[str],
    root: Path,
    globs: list[str] | None = None,
) -> list[tuple[str, int, str]] | None:
    """Use ripgrep to collect candidate matching lines; None means fallback."""
    rg = find_tool("rg")
    if not rg or not paths or not terms:
        return None
    cmd = [
        rg,
        "--json",
        "--fixed-strings",
        "--ignore-case",
        "--no-ignore",
        "--no-messages",
    ]
    for pattern in globs or []:
        cmd.extend(["--glob", pattern])
    for term in terms:
        cmd.extend(["-e", term])
    cmd.extend(paths)
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode not in (0, 1):
        return None
    matches: list[tuple[str, int, str]] = []
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "match":
            continue
        data = event.get("data", {})
        path = data.get("path", {}).get("text", "")
        number = data.get("line_number", 0)
        text = data.get("lines", {}).get("text", "").rstrip("\n")
        if path:
            matches.append(
                (os.path.normpath(path).replace(os.sep, "/"), number, text)
            )
    return matches


def markdown_anchors(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r'<a id="([^"]+)"></a>', text))


def split_cells(line: str) -> list[str]:
    return [cell.strip() for cell in PIPE_SPLIT_RE.split(line.strip().strip("|"))]


def extract_cid_label(label: str) -> str:
    match = CID_LABEL_RE.match(label)
    return f"C{match.group(1)}" if match else ""


def extract_cid_hint(key: str) -> str:
    match = CID_HINT_RE.search(key)
    return f"C{match.group(1)}" if match else ""


def extract_verdict(status: str) -> str:
    text = status.strip()
    if not text or text in ("—", "-"):
        return ""
    match = re.search(r"`([^`]+)`", text)
    if match:
        return match.group(1).strip()
    folded = text.casefold()
    for token in KNOWN_VERDICTS:
        if token.casefold() in folded:
            return token
    match = re.search(r"——\s*([A-Za-z0-9_./-]+)", text)
    return match.group(1) if match else ""


def truncate_lines(
    chunk: list[str], max_lines: int, max_chars: int = 0
) -> tuple[list[str], bool]:
    truncated = False
    if max_lines > 0 and len(chunk) > max_lines:
        chunk = chunk[:max_lines]
        truncated = True
    if max_chars > 0:
        kept: list[str] = []
        total = 0
        for line in chunk:
            if kept and total + len(line) + 1 > max_chars:
                truncated = True
                break
            kept.append(line)
            total += len(line) + 1
        if len(kept) < len(chunk):
            truncated = True
            chunk = kept
    return chunk, truncated


def estimate_tokens(text: str) -> int:
    """Rough token estimate: CJK ~1 token/char, other ~4 chars/token."""
    cjk = 0
    for char in text:
        code = ord(char)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk += 1
    other = len(text) - cjk
    return int(cjk + other / 4 + 0.5)


# ---------------------------------------------------------------------------
# Unified repository model
# ---------------------------------------------------------------------------


class Repo:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.math_dir = self.root / "math"
        self.lean_dir = self.root / "lean-math"
        self.index_path = self.math_dir / "section-index.md"
        self.docs_dir = self.root / "docs" / "experiments"
        self.index_dir = self.docs_dir / "experiment-index"
        self.experiments_dir = self.root / "experiments"
        # math caches
        self._math_lines: dict[str, list[str]] = {}
        self._sections: list[Section] | None = None
        self._math_index_rows: list[Section] | None = None
        # experiment caches
        self._directions: list[Direction] | None = None
        self._rows: list[Row] | None = None
        self._bad_rows: list[dict[str, object]] | None = None
        self._experiments: list[Experiment] | None = None
        self._section_index: dict[str, dict[str, str]] | None = None
        self._anchors: dict[str, set[str]] = {}
        self._reference_defs: dict[str, dict[str, str]] = {}

    @staticmethod
    def _looks_like_root(candidate: Path) -> bool:
        has_math = (candidate / "math" / "section-index.md").is_file()
        has_exp = (
            candidate / "docs" / "experiments" / "experiment-index" / "README.md"
        ).is_file() and (candidate / "Experiments.md").is_file()
        return has_math or has_exp

    @classmethod
    def discover(cls, explicit: str | None = None) -> "Repo":
        if explicit:
            candidate = Path(explicit).expanduser()
            if not cls._looks_like_root(candidate):
                raise SystemExit(
                    f"Invalid --root {explicit!r}: expected "
                    "math/section-index.md or Experiments.md + "
                    "docs/experiments/experiment-index/README.md"
                )
            return cls(candidate)
        candidates = []
        if os.environ.get("JEPA_ROOT"):
            candidate = Path(os.environ["JEPA_ROOT"]).expanduser()
            if not cls._looks_like_root(candidate):
                raise SystemExit(
                    f"Invalid JEPA_ROOT {os.environ['JEPA_ROOT']!r}: expected "
                    "math/section-index.md or Experiments.md + "
                    "docs/experiments/experiment-index/README.md"
                )
            return cls(candidate)
        candidates.extend(Path(__file__).resolve().parents)
        candidates.extend(Path.cwd().resolve().parents)
        for candidate in candidates:
            if cls._looks_like_root(candidate):
                return cls(candidate)
        raise SystemExit(
            "Cannot locate JEPA root. Use --root or set JEPA_ROOT; expected "
            "math/section-index.md or Experiments.md + docs/experiments/experiment-index/README.md."
        )

    def require_math(self) -> None:
        if not self.index_path.is_file() or not (
            self.lean_dir / "LeanMath.lean"
        ).is_file():
            raise SystemExit(
                "Math domain unavailable: expected math/section-index.md and "
                "lean-math/LeanMath.lean."
            )

    def require_exp(self) -> None:
        if not (
            self.index_dir / "README.md"
        ).is_file() or not (self.root / "Experiments.md").is_file():
            raise SystemExit(
                "Experiment domain unavailable: expected Experiments.md and "
                "docs/experiments/experiment-index/README.md."
            )

    # ----- math -----

    def math_lines(self, doc: str) -> list[str]:
        if doc not in self._math_lines:
            path = self.math_dir / f"{doc}.md"
            try:
                self._math_lines[doc] = path.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                self._math_lines[doc] = []
        return self._math_lines[doc]

    def sections(self) -> list[Section]:
        if self._sections is not None:
            return self._sections
        sections: list[Section] = []
        for doc in DOCS:
            lines = self.math_lines(doc)
            starts: list[tuple[int, str]] = []
            for number, line in enumerate(lines, 1):
                for match in SECTION_ANCHOR_RE.finditer(line):
                    starts.append((number, match.group(1)))
            for i, (line, sec) in enumerate(starts):
                end = starts[i + 1][0] - 1 if i + 1 < len(starts) else len(lines)
                title = ""
                for candidate in lines[line : min(line + 4, len(lines))]:
                    if candidate.lstrip().startswith("#"):
                        title = candidate.lstrip("# ").strip()
                        break
                sections.append(Section(sec, doc, line, end, title))
            for sec in sections:
                if not sec.status:
                    sec.status = self._index_status(sec.sec, sec.doc)
        self._sections = sections
        return sections

    def _index_status(self, sec: str, doc: str) -> str:
        for row in self.math_index_rows():
            if row.sec == sec and row.doc == doc:
                return row.status
        return ""

    def math_index_rows(self) -> list[Section]:
        if self._math_index_rows is not None:
            return self._math_index_rows
        rows: list[Section] = []
        try:
            lines = self.index_path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return rows
        for number, line in enumerate(lines, 1):
            match = INDEX_LINK_RE.search(line)
            if not match:
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            title = re.sub(r"\$", "", cells[1]) if len(cells) > 1 else ""
            title = re.sub(r"\\[a-zA-Z]+", "", title).replace("`", "")
            status = cells[-1] if len(cells) >= 3 else ""
            rows.append(
                Section(
                    sec=match.group(3),
                    doc=match.group(2),
                    line=number,
                    title=title.strip(),
                    status=status,
                )
            )
        self._math_index_rows = rows
        return rows

    @classmethod
    def normalize_sec(cls, value: str) -> str:
        value = unicodedata.normalize("NFC", value.strip())
        match = re.search(r"sec-([^#\s]+)$", value)
        if match:
            value = match.group(1)
        elif value.startswith("#"):
            value = value[1:]
        if value.startswith("sec-"):
            value = value[4:]
        if value.startswith("§"):
            value = value[1:]
        return value.rstrip(".,)")

    def find_section(self, value: str) -> list[Section]:
        sec = self.normalize_sec(value)
        sections = self.sections()
        exact = [item for item in sections if item.sec == sec]
        if exact:
            return exact
        folded = fold_text(sec)
        insensitive = [item for item in sections if fold_text(item.sec) == folded]
        if insensitive:
            return insensitive
        return [item for item in sections if item.sec.startswith(sec)]

    def lean_files(self, include_scratch: bool = False) -> list[Path]:
        base = self.lean_dir / "LeanMath"
        if not base.is_dir():
            return []
        files = sorted(base.rglob("*.lean"))
        if not include_scratch:
            files = [
                path
                for path in files
                if "scratch" not in path.relative_to(base).parts
            ]
        return files

    def print_section(self, section: Section, max_lines: int, max_chars: int = 0) -> None:
        lines = self.math_lines(section.doc)
        chunk = lines[section.line - 1 : section.end_line]
        print(
            f"# {section.doc}.md:{section.line}-{section.end_line} "
            f"§{section.sec} [{section.status or 'unindexed'}]"
        )
        chunk, truncated = truncate_lines(chunk, max_lines, max_chars)
        print("\n".join(chunk))
        if truncated:
            if max_chars > 0:
                limit = (
                    f"{max_lines} lines / {max_chars} chars"
                    if max_lines > 0
                    else f"{max_chars} chars"
                )
                print(
                    f"\n... truncated at {limit}; rerun with --max-lines 0 "
                    "--max-chars 0 or a narrower child section."
                )
            else:
                print(
                    f"\n... truncated at {max_lines} lines; rerun with --max-lines 0 "
                    "or a narrower child section."
                )

    def related_lean(self, section: Section) -> list[tuple[Path, int, str]]:
        lines = self.math_lines(section.doc)
        body = "\n".join(lines[section.line - 1 : section.end_line])
        candidates = set(LEAN_PATH_RE.findall(body))
        resolved: dict[Path, tuple[int, str]] = {}
        all_files = self.lean_files(include_scratch=True)
        by_name = {path.name: path for path in all_files}
        for candidate in candidates:
            name = Path(candidate).name
            if name in by_name:
                path = by_name[name]
                resolved[path] = (1, "")
        needle = fold_text(section.sec)
        for path in all_files:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                folded_line = fold_text(line)
                if f"§{needle}" in folded_line or f"sec-{needle}" in folded_line:
                    resolved[path] = (number, line.strip())
                    break
        return [(path, value[0], value[1]) for path, value in sorted(resolved.items())]

    def related_code(self, section: Section) -> list[str]:
        lines = self.math_lines(section.doc)
        body = "\n".join(lines[section.line - 1 : section.end_line])
        paths = set(CODE_PATH_RE.findall(body))
        paths.update(
            str(Path(path).relative_to(self.root))
            for path in ABS_CODE_PATH_RE.findall(body)
            if Path(path).is_relative_to(self.root)
        )
        return sorted(path for path in paths if (self.root / path).exists())

    # ----- experiments -----

    def directions(self) -> list[Direction]:
        if self._directions is not None:
            return self._directions
        directions: list[Direction] = []
        readme = self.index_dir / "README.md"
        if not readme.is_file():
            self._directions = directions
            return directions
        for line in readme.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|"):
                continue
            cells = split_cells(line)
            if len(cells) < 3:
                continue
            match = LINK_RE.search(cells[2])
            if not match or not match.group(2).endswith(".md"):
                continue
            slug = Path(match.group(2)).stem
            page = self.index_dir / f"{slug}.md"
            if not page.is_file():
                continue
            title_cell = cells[0].replace("*", "").strip()
            declared = 0
            count_match = re.search(r"（(\d+)）\s*$", title_cell)
            if count_match:
                declared = int(count_match.group(1))
                title_cell = title_cell[: count_match.start()].strip()
            directions.append(
                Direction(
                    slug=slug,
                    title=title_cell,
                    focus=cells[1].strip(),
                    declared_count=declared,
                    path=str(page.relative_to(self.root)),
                )
            )
        self._directions = directions
        return directions

    def rows(self) -> list[Row]:
        if self._rows is not None:
            return self._rows
        rows: list[Row] = []
        bad_rows: list[dict[str, object]] = []
        for direction in self.directions():
            page = self.root / direction.path
            page_dir = Path(direction.path).parent
            for number, line in enumerate(
                page.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.startswith("|"):
                    continue
                cells = split_cells(line)
                first = cells[0] if cells else ""
                if not DATE_RE.match(first):
                    continue
                if len(cells) != 5:
                    bad_rows.append(
                        {
                            "direction": direction.slug,
                            "page": direction.path,
                            "line": number,
                            "columns": len(cells),
                            "preview": line.strip()[:160],
                        }
                    )
                    continue
                date, exp_cell, title, status, other = cells
                link = LINK_RE.search(exp_cell)
                if link:
                    label = link.group(1).strip()
                    href = link.group(2).strip()
                    if href.startswith(("http://", "https://", "/")):
                        target = href
                    else:
                        target = os.path.normpath(
                            (page_dir / href).as_posix()
                        ).replace(os.sep, "/")
                    target_path = Path(target)
                    key = (
                        target_path.parent.name
                        if target_path.name.lower() == "readme.md"
                        else target_path.stem
                    )
                    placeholder = False
                else:
                    match = BACKTICK_RE.search(exp_cell)
                    key = (match.group(1) if match else exp_cell).strip().strip("`")
                    label = key
                    href = ""
                    target = f"experiments/{key}/README.md" if key else ""
                    placeholder = True
                cid = extract_cid_label(label) or extract_cid_hint(key)
                rows.append(
                    Row(
                        direction=direction.slug,
                        page=direction.path,
                        line=number,
                        date=date,
                        label=label,
                        href=href,
                        target=target,
                        key=key,
                        cid=cid,
                        title=title,
                        status=status,
                        verdict=extract_verdict(status),
                        other=other,
                        placeholder=placeholder,
                    )
                )
        self._rows = rows
        self._bad_rows = bad_rows
        return rows

    def bad_rows(self) -> list[dict[str, object]]:
        if self._bad_rows is None:
            self.rows()
        return self._bad_rows or []

    def experiments(self) -> list[Experiment]:
        if self._experiments is not None:
            return self._experiments
        groups: dict[str, list[Row]] = {}
        for row in self.rows():
            if row.key:
                groups.setdefault(row.key, []).append(row)
        experiments: list[Experiment] = []
        for key, rows in groups.items():
            ordered = sorted(
                rows, key=lambda item: (item.date, item.page, item.line), reverse=True
            )

            def first_non_dash(attribute: str) -> str:
                for row in ordered:
                    value = getattr(row, attribute).strip()
                    if value and value not in ("—", "-"):
                        return value
                return getattr(ordered[0], attribute).strip()

            title = first_non_dash("title")
            status = first_non_dash("status")
            cid = next((row.cid for row in ordered if row.cid), "")
            verdict = extract_verdict(status) or next(
                (row.verdict for row in ordered if row.verdict), ""
            )
            readme = next(
                (row.target for row in ordered if row.target and not row.placeholder),
                ordered[0].target,
            )
            placeholder = all(row.placeholder for row in ordered)
            directions = sorted({row.direction for row in ordered})
            experiments.append(
                Experiment(
                    key=key,
                    cid=cid,
                    date=ordered[0].date,
                    title=title,
                    status=status,
                    verdict=verdict,
                    directions=directions,
                    readme=readme,
                    placeholder=placeholder,
                    rows=ordered,
                    indexed=True,
                )
            )
        experiments.sort(key=lambda item: (item.date, item.key), reverse=True)
        self._experiments = experiments
        return experiments

    def local_experiments(self) -> list[Experiment]:
        """Build Experiment records for local dirs missing from experiment-index."""
        indexed_keys = {item.key for item in self.experiments()}
        local_dirs = self.local_dirs()
        experiments: list[Experiment] = []
        for name in local_dirs:
            if name in indexed_keys:
                continue
            base = self.experiments_dir / name
            readme = f"experiments/{name}/README.md"
            readme_path = self.root / readme
            date_match = re.match(r"(\d{4}-\d{2}-\d{2})", name)
            date = date_match.group(1) if date_match else ""
            title = name
            status = ""
            if readme_path.is_file():
                try:
                    lines = readme_path.read_text(encoding="utf-8").splitlines()
                except UnicodeDecodeError:
                    lines = []
                for line in lines[:80]:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break
                for line in lines[:120]:
                    match = re.match(r"-\s*\*\*状态\*\*[：:]\s*(.+)$", line.strip())
                    if match:
                        status = re.sub(r"\*\*", "", match.group(1)).strip()
                        break
                if not status:
                    for line in lines[:120]:
                        match = re.match(r"status:\s*(.+)$", line.strip(), re.I)
                        if match:
                            status = match.group(1).strip()
                            break
            experiments.append(
                Experiment(
                    key=name,
                    cid=extract_cid_hint(name),
                    date=date,
                    title=title,
                    status=status,
                    verdict=extract_verdict(status),
                    directions=[],
                    readme=readme,
                    placeholder=not readme_path.is_file(),
                    rows=[],
                    indexed=False,
                )
            )
        experiments.sort(key=lambda item: (item.date, item.key), reverse=True)
        return experiments

    def readme_heading(self, readme_rel: str) -> str:
        path = self.root / readme_rel if readme_rel else None
        if not path or not path.is_file():
            return ""
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("# "):
                    return line[2:].strip()
        except UnicodeDecodeError:
            return ""
        return ""

    def experiment_payload(self, experiment: Experiment) -> dict[str, object]:
        readme_exists = bool(experiment.readme) and (
            self.root / experiment.readme
        ).is_file()
        title = experiment.title
        index_title = ""
        if title.endswith("…") and readme_exists:
            heading = self.readme_heading(experiment.readme)
            if heading:
                index_title = title
                title = heading
        payload: dict[str, object] = {
            "id": experiment.cid or experiment.key,
            "key": experiment.key,
            "cid": experiment.cid,
            "date": experiment.date,
            "title": title,
            "status": experiment.status,
            "verdict": experiment.verdict,
            "directions": experiment.directions,
            "readme": experiment.readme,
            "readme_exists": readme_exists,
            "placeholder": experiment.placeholder,
            "indexed": experiment.indexed,
            "sources": [
                {"page": row.page, "line": row.line} for row in experiment.rows
            ],
        }
        if index_title:
            payload["index_title"] = index_title
        return payload

    def find_experiments(
        self, value: str, include_unindexed: bool = False
    ) -> list[Experiment]:
        query = value.strip().lower()
        if query.startswith("experiments/"):
            query = query[len("experiments/") :]
        query = query.rstrip("/")
        if query.endswith("/readme.md"):
            query = query[: -len("/readme.md")]
        if not query:
            return []
        cid_query = f"c{query}" if query.isdigit() else query

        def search(pool: list[Experiment]) -> list[Experiment]:
            exact = [
                item
                for item in pool
                if item.key.lower() == query
                or (item.cid and item.cid.lower() == cid_query)
            ]
            if exact:
                return exact
            prefix = [
                item
                for item in pool
                if item.key.lower().startswith(query)
                or (item.cid and item.cid.lower().startswith(cid_query))
            ]
            if prefix:
                return prefix
            return [
                item
                for item in pool
                if query in item.key.lower()
                or (item.cid and query in item.cid.lower())
            ]

        indexed = self.experiments()
        matches = search(indexed)
        if include_unindexed:
            local = self.local_experiments()
            return search(indexed + local)
        if matches:
            return matches
        return search(self.local_experiments())

    def local_dirs(self) -> list[str]:
        if not self.experiments_dir.is_dir():
            return []
        return sorted(
            path.name
            for path in self.experiments_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )

    def section_index(self) -> dict[str, dict[str, str]]:
        if self._section_index is not None:
            return self._section_index
        rows: dict[str, dict[str, str]] = {}
        path = self.math_dir / "section-index.md"
        if not path.is_file():
            self._section_index = rows
            return rows
        for line in path.read_text(encoding="utf-8").splitlines():
            match = INDEX_LINK_RE.search(line)
            if not match:
                continue
            cells = split_cells(line)
            title = cells[1] if len(cells) > 1 else ""
            status = cells[-1] if len(cells) >= 3 else ""
            rows[match.group(3)] = {
                "sec": match.group(3),
                "doc": match.group(2),
                "title": title,
                "status": status,
            }
        self._section_index = rows
        return rows

    def anchors(self, doc: str) -> set[str]:
        if doc not in self._anchors:
            path = self.math_dir / f"{doc}.md"
            self._anchors[doc] = (
                set(
                    re.findall(
                        r'<a id="sec-([^"]+)"></a>',
                        path.read_text(encoding="utf-8"),
                    )
                )
                if path.is_file()
                else set()
            )
        return self._anchors[doc]

    @staticmethod
    def _ref_key(label: str) -> str:
        return " ".join(label.split()).casefold()

    def reference_defs(self, page_rel: str) -> dict[str, str]:
        if page_rel not in self._reference_defs:
            defs: dict[str, str] = {}
            path = self.root / page_rel
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    match = REF_DEF_LINE_RE.match(line.strip())
                    if match:
                        defs[self._ref_key(match.group(1))] = match.group(2).strip()
            self._reference_defs[page_rel] = defs
        return self._reference_defs[page_rel]

    def resolve_other_links(
        self, row: Row
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Resolve inline and reference-style links in the other-direction cell."""
        links: list[tuple[str, str]] = []
        problems: list[str] = []
        cell = row.other
        for match in LINK_RE.finditer(cell):
            links.append((match.group(1), match.group(2)))
        rest = LINK_RE.sub("", cell)
        defs = self.reference_defs(row.page)
        for match in re.finditer(r"\[([^\]]+)\]\[([^\]]*)\]", rest):
            label = match.group(1).strip()
            ref = match.group(2).strip() or label
            href = defs.get(self._ref_key(ref))
            if href:
                links.append((label, href))
            else:
                problems.append(
                    f"missing reference definition [{ref}] in "
                    f"{row.page}:{row.line}"
                )
        rest = re.sub(r"\[([^\]]+)\]\[([^\]]*)\]", "", rest)
        for match in re.finditer(r"\[([^\]]+)\]", rest):
            label = match.group(1).strip()
            href = defs.get(self._ref_key(label))
            if href:
                links.append((label, href))
            else:
                problems.append(
                    f"unresolved reference link [{label}] in "
                    f"{row.page}:{row.line}"
                )
        return links, problems

    def raw_files(self, key: str, limit: int = 200) -> dict[str, object]:
        base = self.experiments_dir / key
        raw = base / "raw"
        if not raw.is_dir():
            return {
                "exists": base.is_dir(),
                "count": 0,
                "files": [],
                "truncated": False,
            }
        files = sorted(
            path.relative_to(self.root).as_posix()
            for path in raw.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
        )
        return {
            "exists": True,
            "count": len(files),
            "files": files[:limit],
            "truncated": len(files) > limit,
        }


# ---------------------------------------------------------------------------
# Math commands
# ---------------------------------------------------------------------------


def cmd_math_status(repo: Repo, args: argparse.Namespace) -> int:
    rows = repo.math_index_rows()
    counts: dict[str, int] = {}
    for row in rows:
        key = row.status or "未标注"
        counts[key] = counts.get(key, 0) + 1
    payload = {
        "root": str(repo.root),
        "indexed_sections": len(rows),
        "status_counts": counts,
        "lean_files": len(repo.lean_files()),
        "contract": "math/current-contract.md",
    }
    if args.json or args.jq:
        return emit_json(payload, args)
    print(f"root: {repo.root}")
    print(f"indexed sections: {len(rows)}")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
    print(f"Lean proof files excluding scratch: {len(repo.lean_files())}")
    return 0


def snippet_text(text: str, limit: int) -> str:
    stripped = text.strip()
    if limit <= 0:
        return stripped
    return stripped[:limit]


def math_full_text_matches(
    repo: Repo,
    terms: list[str],
    docs: tuple[str, ...],
    limit: int,
    snippet_chars: int,
) -> list[dict[str, object]]:
    """Whitespace-tolerant math full-text search mapped back to sections."""
    patterns: list[re.Pattern[str]] = []
    for term in terms:
        compact = "".join(term.split())
        if not compact:
            continue
        patterns.append(
            re.compile(r"\s*".join(re.escape(ch) for ch in compact), re.I)
        )
    if not patterns:
        return []
    all_sections = repo.sections()
    index_titles = {
        (row.doc, row.sec): row.title for row in repo.math_index_rows()
    }
    results: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for doc in docs:
        lines = repo.math_lines(doc)
        blocks: list[tuple[Section | None, int, list[str]]] = []
        if doc == "current-contract":
            blocks.append((None, 1, lines))
        else:
            for section in all_sections:
                if section.doc != doc:
                    continue
                end = section.end_line or len(lines)
                blocks.append((section, section.line, lines[section.line - 1 : end]))
        for section, start_line, body_lines in blocks:
            body = "\n".join(body_lines)
            if not body:
                continue
            if len(patterns) == 1:
                matches = list(patterns[0].finditer(body))
                if not matches:
                    continue
                for match in matches:
                    if len(results) >= limit:
                        return results
                    pos = match.start()
                    line_no = start_line + body.count("\n", 0, pos)
                    key = (f"math/{doc}.md", line_no)
                    if key in seen:
                        continue
                    seen.add(key)
                    end_pos = max(pos, match.end() - 1)
                    end_line_no = start_line + body.count("\n", 0, end_pos)
                    start_idx = line_no - start_line
                    end_idx = end_line_no - start_line
                    parts = []
                    for idx in range(start_idx, end_idx + 1):
                        if 0 <= idx < len(body_lines):
                            parts.append(body_lines[idx].strip())
                    snippet = " ".join(parts)
                    results.append(
                        {
                            "path": f"math/{doc}.md",
                            "line": line_no,
                            "text": snippet_text(snippet, snippet_chars),
                            "sec": section.sec if section else None,
                            "doc": doc,
                            "title": (
                                index_titles.get(
                                    (section.doc, section.sec), section.title
                                )
                                if section
                                else ""
                            ),
                            "status": section.status if section else "",
                        }
                    )
            else:
                hits = [pattern.search(body) for pattern in patterns]
                if any(hit is None for hit in hits):
                    continue
                match = hits[0]
                assert match is not None
                line_no = start_line + body.count("\n", 0, match.start())
                key = (f"math/{doc}.md", line_no)
                if key in seen:
                    continue
                seen.add(key)
                idx = line_no - start_line
                snippet = body_lines[idx].strip() if 0 <= idx < len(body_lines) else ""
                results.append(
                    {
                        "path": f"math/{doc}.md",
                        "line": line_no,
                        "text": snippet_text(snippet, snippet_chars),
                        "sec": section.sec if section else None,
                        "doc": doc,
                        "title": (
                            index_titles.get(
                                (section.doc, section.sec), section.title
                            )
                            if section
                            else ""
                        ),
                        "status": section.status if section else "",
                    }
                )
                if len(results) >= limit:
                    return results
    return results


def cmd_math_find(repo: Repo, args: argparse.Namespace) -> int:
    terms = [fold_text(term) for term in args.query]
    compact_terms = ["".join(term.split()) for term in terms]
    doc_filter = getattr(args, "doc", None)
    index_rows = repo.math_index_rows()
    candidates = list(index_rows)
    indexed_keys = {(row.doc, row.sec) for row in index_rows}
    seen_keys = set(indexed_keys)
    for section in repo.sections():
        key = (section.doc, section.sec)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append(section)
    if doc_filter:
        candidates = [row for row in candidates if row.doc == doc_filter]
    if args.status:
        wanted = fold_text(args.status)
        candidates = [
            row
            for row in candidates
            if wanted in fold_text(row.status or "unindexed")
        ]
    exact: list[Section] = []
    partial: list[tuple[int, int, Section]] = []
    for order, row in enumerate(candidates):
        haystack = fold_text(f"§{row.sec} {row.title} {row.doc} {row.status}")
        compact = "".join(haystack.split())
        matched = sum(
            1
            for term, compact_term in zip(terms, compact_terms)
            if term in haystack or (compact_term and compact_term in compact)
        )
        if matched == len(terms):
            exact.append(row)
        elif len(terms) > 1 and matched > 0:
            partial.append((matched, order, row))
    if exact:
        results = exact[: args.limit]
    else:
        partial.sort(key=lambda item: (-item[0], item[1]))
        results = [row for _, _, row in partial[: args.limit]]
        if results:
            print(
                "No row matched all terms; showing partial index matches.",
                file=sys.stderr,
            )
    used_partial = not bool(exact) and bool(results)
    real_sections = {(item.doc, item.sec): item for item in repo.sections()}
    enriched: list[Section] = []
    for row in results:
        actual = real_sections.get((row.doc, row.sec))
        if actual:
            enriched.append(replace(row, line=actual.line, end_line=actual.end_line))
        else:
            enriched.append(row)
    results = enriched
    full_matches: list[dict[str, object]] = []
    if args.full_text:
        docs = (doc_filter,) if doc_filter else ("current-contract",) + DOCS
        full_matches = math_full_text_matches(
            repo, args.query, docs, args.limit, args.snippet_chars
        )
    if args.json or args.jq:
        payload = {
            "matches": [asdict(row) for row in results],
            "full_text": full_matches,
            "partial": used_partial,
        }
        emit_json(payload, args)
        return 0 if results or full_matches else 1
    if not results:
        if args.full_text:
            print("No matching section-index row.")
        else:
            print("No matching section-index row. Try `lean` or `find --full-text`.")
    else:
        for row in results:
            print(
                f"§{row.sec}\t{row.doc}.md#{row.sec}\t"
                f"[{row.status or 'unindexed'}]\t{row.title}"
            )
    if args.full_text:
        print("\n-- full-text matches --")
        if full_matches:
            for hit in full_matches:
                if hit.get("sec"):
                    print(
                        f"§{hit['sec']}\t{hit['doc']}.md#{hit['sec']}\t"
                        f"[{hit['status'] or 'unindexed'}]\t{hit['title']} — "
                        f"{hit['path']}:{hit['line']}: {hit['text']}"
                    )
                else:
                    print(f"{hit['path']}:{hit['line']}: {hit['text']}")
        else:
            print("(none)")
    return 0 if results or full_matches else 1


def choose_math_section(
    repo: Repo, matches: list[Section], value: str, doc: str | None = None
) -> tuple[Section | None, list[Section]]:
    """Resolve exact/prefix matches; prefer a unique indexed section on duplicates."""
    if doc:
        matches = [item for item in matches if item.doc == doc]
    if not matches:
        return None, []
    exact = [item for item in matches if item.sec == repo.normalize_sec(value)]
    pool = exact or matches
    if len(pool) == 1:
        return pool[0], pool
    indexed_keys = {(row.doc, row.sec) for row in repo.math_index_rows()}
    indexed = [item for item in pool if (item.doc, item.sec) in indexed_keys]
    if len(indexed) == 1:
        others = [item for item in pool if item is not indexed[0]]
        if others:
            print(
                f"Multiple sections named §{indexed[0].sec}; candidates:",
                file=sys.stderr,
            )
            for item in pool[:10]:
                print(
                    f"  §{item.sec} ({item.doc}) line {item.line} "
                    f"[{item.status or 'unindexed'}] {item.title}",
                    file=sys.stderr,
                )
        print(
            f"Using indexed {indexed[0].doc}.md (use --doc to select).",
            file=sys.stderr,
        )
        return indexed[0], pool
    return None, pool


def cmd_math_get(repo: Repo, args: argparse.Namespace) -> int:
    matches = repo.find_section(args.section)
    doc = getattr(args, "doc", None)
    if doc:
        matches = [item for item in matches if item.doc == doc]
    if not matches:
        suffix = f" in {doc}.md" if doc else ""
        print(f"Section not found{suffix}: {args.section}", file=sys.stderr)
        return 1
    if len(matches) > 1 and not args.all:
        exact = [
            item for item in matches if item.sec == repo.normalize_sec(args.section)
        ]
        if len(exact) == 1:
            matches = exact
        elif len(exact) > 1:
            section, _ = choose_math_section(repo, matches, args.section, doc)
            if section is None:
                print("Ambiguous section prefix; candidates:", file=sys.stderr)
                for item in matches[:30]:
                    print(
                        f"  §{item.sec} ({item.doc}) line {item.line} "
                        f"[{item.status or 'unindexed'}] {item.title}",
                        file=sys.stderr,
                    )
                return 2
            matches = [section]
        else:
            print("Ambiguous section prefix; candidates:", file=sys.stderr)
            for item in matches[:30]:
                print(
                    f"  §{item.sec} ({item.doc}) line {item.line} "
                    f"[{item.status or 'unindexed'}] {item.title}",
                    file=sys.stderr,
                )
            return 2
    if args.json or args.jq:
        return emit_json([asdict(item) for item in matches], args)
    for item in matches:
        repo.print_section(item, args.max_lines, args.max_chars)
    return 0


def cmd_math_route(repo: Repo, args: argparse.Namespace) -> int:
    matches = repo.find_section(args.section)
    doc = getattr(args, "doc", None)
    if doc:
        matches = [item for item in matches if item.doc == doc]
    if not matches:
        suffix = f" in {doc}.md" if doc else ""
        print(f"Section not found{suffix}: {args.section}", file=sys.stderr)
        return 1
    section, pool = choose_math_section(repo, matches, args.section, doc)
    if section is None:
        print("Ambiguous section prefix; candidates:", file=sys.stderr)
        for item in pool[:30]:
            print(
                f"  §{item.sec} ({item.doc}) line {item.line} "
                f"[{item.status or 'unindexed'}] {item.title}",
                file=sys.stderr,
            )
        return 2
    index_row = next(
        (
            row
            for row in repo.math_index_rows()
            if row.sec == section.sec and row.doc == section.doc
        ),
        None,
    )
    lean = repo.related_lean(section)
    code = repo.related_code(section)
    payload = {
        "section": asdict(section),
        "index": asdict(index_row) if index_row else None,
        "contract": "math/current-contract.md",
        "lean": [
            {
                "path": str(path.relative_to(repo.root)),
                "line": line,
                "context": context,
            }
            for path, line, context in lean
        ],
        "code": code,
        "commands": {
            "read": f"{python_cmd()} {TOOL_PATH} math get {section.sec}",
            "build_module": (
                f"cd lean-math && lake env lean "
                f"{lean[0][0].relative_to(repo.lean_dir)}"
                if lean
                else None
            ),
        },
    }
    if args.json or args.jq:
        return emit_json(payload, args)
    print(f"§{section.sec} — {section.title or (index_row.title if index_row else '')}")
    print(
        f"status: {section.status or (index_row.status if index_row else 'unindexed')}"
    )
    print(f"math/{section.doc}.md:{section.line}-{section.end_line}")
    print("default contract: math/current-contract.md")
    print("\nLean references:")
    if lean:
        for path, line, context in lean:
            suffix = f":{line}" if line else ""
            print(f"  {path.relative_to(repo.root)}{suffix}")
            if context:
                print(f"    {context}")
    else:
        print("  no direct .lean path found in this section; search by theorem or keyword")
    print("\nCode paths named in the section:")
    for path in code:
        print(f"  {path}")
    if not code:
        print("  none detected; inspect current source separately before implementation")
    print("\nNext command:")
    print(f"  {payload['commands']['read']}")
    return 0


def cmd_math_lean(repo: Repo, args: argparse.Namespace) -> int:
    terms = [fold_text(term) for term in args.query]
    files = repo.lean_files(include_scratch=args.scratch)
    rel_paths = [path.relative_to(repo.root).as_posix() for path in files]
    results: list[tuple[str, int, str]] = []
    candidates = None
    if rg_enabled(args):
        candidates = rg_json_matches(rel_paths, args.query, repo.root)
    if candidates is not None:
        order = {path: index for index, path in enumerate(rel_paths)}
        for path, number, text in candidates:
            path = os.path.normpath(path)
            if args.theorems and not re.match(
                r"\s*(?:private\s+)?(?:theorem|lemma)\b", text
            ):
                continue
            if all(term in fold_text(text) for term in terms):
                results.append((path, number, text.strip()))
        results.sort(key=lambda item: (order.get(item[0], 10**9), item[1]))
        results = results[: args.limit]
    else:
        for path, rel in zip(files, rel_paths):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(lines, 1):
                if args.theorems and not re.match(
                    r"\s*(?:private\s+)?(?:theorem|lemma)\b", line
                ):
                    continue
                if all(term in fold_text(line) for term in terms):
                    results.append((rel, number, line.strip()))
                    if len(results) >= args.limit:
                        break
            if len(results) >= args.limit:
                break
    if args.json or args.jq:
        payload = [
            {"path": path, "line": line, "text": text}
            for path, line, text in results
        ]
        emit_json(payload, args)
    else:
        for path, line, text in results:
            print(f"{path}:{line}: {text[:500]}")
        if not results:
            print("No Lean declarations or lines matched.")
    return 0 if results else 1


def strip_lean_comments(text: str) -> str:
    """Replace comments with spaces while preserving line numbers and strings."""
    out: list[str] = []
    i = 0
    block_depth = 0
    in_line = False
    in_string = False
    escaped = False
    while i < len(text):
        char = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_line:
            if char == "\n":
                in_line = False
                out.append(char)
            else:
                out.append(" ")
            i += 1
            continue
        if block_depth:
            if text.startswith("/-", i):
                block_depth += 1
                out.extend([" ", " "])
                i += 2
            elif text.startswith("-/", i):
                block_depth -= 1
                out.extend([" ", " "])
                i += 2
            else:
                out.append(char if char == "\n" else " ")
                i += 1
            continue
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if text.startswith("--", i):
            in_line = True
            out.extend([" ", " "])
            i += 2
        elif text.startswith("/-", i):
            block_depth = 1
            out.extend([" ", " "])
            i += 2
        elif char == '"':
            in_string = True
            out.append(char)
            i += 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


def parse_claims(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, str]] = []
    errors: list[str] = []
    start = None
    for index, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        cells = split_cells(line)
        if tuple(cell.strip() for cell in cells) == CLAIM_COLUMNS:
            start = index + 1
            break
    if start is None:
        errors.append(
            "claims.md: missing table header | "
            + " | ".join(CLAIM_COLUMNS)
            + " |"
        )
        return rows, errors
    for index in range(start, len(lines)):
        stripped = lines[index].strip()
        if not stripped.startswith("|"):
            break
        if SEPARATOR_ROW_RE.match(stripped):
            continue
        cells = [cell.replace("\\|", "|") for cell in split_cells(lines[index])]
        number = index + 1
        if len(cells) != len(CLAIM_COLUMNS):
            errors.append(
                f"claims.md:{number}: expected {len(CLAIM_COLUMNS)} cells, "
                f"got {len(cells)} (escape literal '|' as '\\|')"
            )
            continue
        row = dict(zip(CLAIM_COLUMNS, cells))
        row["line"] = str(number)
        rows.append(row)
    return rows, errors


def resolve_inside(base: Path, relative: str) -> Path | None:
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate


def lean_theorem_names(path: Path) -> set[str]:
    code = strip_lean_comments(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    scopes: list[tuple[str, str]] = []
    for line in code.splitlines():
        stripped = line.strip()
        namespace = re.match(r"^namespace\s+([A-Za-z0-9_.]+)\b", stripped)
        if namespace:
            scopes.append(("namespace", namespace.group(1)))
            continue
        if re.match(r"^mutual(?:\s|$)", stripped):
            # `mutual ... end` 也使用裸 `end`；不记录会让后面的裸 `end`
            # 误弹掉外层 namespace/section，导致命名空间限定名漏检。
            scopes.append(("mutual", ""))
            continue
        section = re.match(r"^section(?:\s+([A-Za-z0-9_.]+))?\s*$", stripped)
        if section:
            scopes.append(("section", section.group(1) or ""))
            continue
        end = re.match(r"^end(?:\s+([A-Za-z0-9_.]+))?\s*$", stripped)
        if end:
            if scopes:
                end_name = end.group(1)
                if end_name:
                    for index in range(len(scopes) - 1, -1, -1):
                        if scopes[index][1] == end_name:
                            del scopes[index:]
                            break
                    else:
                        scopes.pop()
                else:
                    scopes.pop()
            continue
        match = LEAN_DECL_RE.match(line)
        if match:
            name = match.group(1)
            names.add(name)
            prefix = ".".join(
                scope for kind, scope in scopes if kind == "namespace" and scope
            )
            if prefix:
                names.add(f"{prefix}.{name}")
    return names


def _find_python_symbol(body: list[ast.stmt], name: str) -> ast.AST | None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name:
                return node
        elif isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return node
        elif isinstance(node, (ast.If, ast.Try)):
            found = _find_python_symbol(node.body, name)
            if found is not None:
                return found
    return None


def python_symbol_exists(
    path: Path, parts: list[str], cache: dict[Path, ast.AST | None]
) -> bool:
    if path not in cache:
        try:
            cache[path] = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            cache[path] = None
    tree = cache[path]
    if tree is None:
        return False
    body = tree.body
    for index, part in enumerate(parts):
        found = _find_python_symbol(body, part)
        if found is None:
            return False
        if index < len(parts) - 1:
            if not isinstance(found, ast.ClassDef):
                return False
            body = found.body
    return True


def validate_claims(
    repo: Repo,
    registered: set[str],
    index_rows: list[Section],
    *,
    strict: bool,
) -> tuple[int, list[str], list[str]]:
    path = repo.math_dir / "claims.md"
    if not path.is_file():
        return 0, [], ["math/claims.md not found; claims registry check skipped"]
    claim_rows, errors = parse_claims(path)
    warnings: list[str] = []
    indexed = {(row.doc, row.sec) for row in index_rows}
    known_ids: set[str] = set()
    lean_cache: dict[Path, set[str]] = {}
    py_cache: dict[Path, ast.AST | None] = {}
    lean_base = repo.lean_dir / "LeanMath"
    for row in claim_rows:
        number = row["line"]
        claim_id = row["claim_id"].strip()
        loc = f"claims.md:{number} ({claim_id or '?'})"
        if not claim_id:
            errors.append(f"{loc}: empty claim_id")
        elif not CLAIM_ID_RE.match(claim_id):
            errors.append(
                f"{loc}: invalid claim_id {claim_id!r}; use letters, digits, _ . -"
            )
        elif claim_id in known_ids:
            errors.append(f"{loc}: duplicate claim_id")
        else:
            known_ids.add(claim_id)
        status = row["status"].strip()
        if status not in CLAIM_STATUS_DOCS:
            errors.append(
                f"{loc}: invalid status {status!r}; expected one of "
                + ", ".join(CLAIM_STATUS_DOCS)
            )
        section = row["section"].strip()
        match = CLAIM_SECTION_RE.match(section)
        if not match:
            errors.append(
                f"{loc}: section must be <doc>#sec-<num>, got {section!r}"
            )
        else:
            doc, sec = match.group(1), match.group(2)
            expected_doc = CLAIM_STATUS_DOCS.get(status)
            if expected_doc and doc != expected_doc:
                errors.append(
                    f"{loc}: status {status} expects {expected_doc}#sec-*, "
                    f"got {section}"
                )
            if (doc, sec) not in indexed:
                errors.append(
                    f"{loc}: section {section} not found in section-index.md"
                )
            if f"sec-{sec}" not in markdown_anchors(repo.math_dir / f"{doc}.md"):
                errors.append(
                    f"{loc}: anchor sec-{sec} missing in math/{doc}.md"
                )
        lean_value = row["lean"].strip()
        if lean_value in ("", "-"):
            if status in ("verified", "partial"):
                errors.append(f"{loc}: status {status} requires a lean anchor")
        else:
            lean_anchors = [
                item.strip() for item in lean_value.split(";") if item.strip()
            ]
            if not lean_anchors:
                errors.append(f"{loc}: lean anchor lists no theorem name")
            for lean_anchor in lean_anchors:
                if ":" not in lean_anchor:
                    errors.append(
                        f"{loc}: lean anchor must be 'file : theorem1, theorem2', "
                        f"got {lean_anchor!r}"
                    )
                    continue
                lean_rel, names_part = lean_anchor.split(":", 1)
                lean_rel = lean_rel.strip().strip("`")
                if lean_rel.startswith("./"):
                    lean_rel = lean_rel[2:]
                for prefix in ("lean-math/LeanMath/", "LeanMath/", "lean-math/"):
                    if lean_rel.startswith(prefix):
                        lean_rel = lean_rel[len(prefix) :]
                        break
                names = [
                    name.strip().strip("`")
                    for name in re.split(r"[,/]", names_part)
                    if name.strip().strip("`")
                ]
                if not names:
                    errors.append(
                        f"{loc}: lean anchor {lean_anchor!r} lists no theorem name"
                    )
                lean_path = resolve_inside(lean_base, lean_rel)
                if lean_path is None:
                    errors.append(
                        f"{loc}: lean path escapes lean-math/LeanMath: {lean_rel}"
                    )
                elif not lean_path.is_file():
                    errors.append(f"{loc}: lean file not found: {lean_rel}")
                else:
                    module = "LeanMath." + ".".join(
                        lean_path.relative_to(lean_base.resolve())
                        .with_suffix("")
                        .parts
                    )
                    if module not in registered:
                        errors.append(
                            f"{loc}: lean file not imported by LeanMath.lean: {module}"
                        )
                    if lean_path not in lean_cache:
                        lean_cache[lean_path] = lean_theorem_names(lean_path)
                    for name in names:
                        if name not in lean_cache[lean_path]:
                            errors.append(
                                f"{loc}: theorem {name} not declared in {lean_rel}"
                            )
        code_value = row["code"].strip()
        if code_value in ("", "-"):
            if status in ("verified", "partial", "measured"):
                errors.append(f"{loc}: status {status} requires a code anchor")
        else:
            for anchor in [item.strip() for item in code_value.split(";") if item.strip()]:
                if "::" not in anchor:
                    errors.append(
                        f"{loc}: code anchor must be path::symbol, got {anchor!r}"
                    )
                    continue
                rel, symbol = anchor.split("::", 1)
                parts = [part for part in re.split(r"\.|::", symbol) if part]
                target = resolve_inside(repo.root, rel.strip())
                if target is None:
                    errors.append(f"{loc}: code path escapes repo: {rel}")
                elif not target.is_file():
                    errors.append(f"{loc}: code file not found: {rel}")
                elif target.suffix != ".py":
                    errors.append(f"{loc}: code anchor must target a .py file: {rel}")
                elif not parts:
                    errors.append(f"{loc}: empty code symbol in {anchor!r}")
                elif not python_symbol_exists(target, parts, py_cache):
                    errors.append(f"{loc}: code symbol {symbol} not found in {rel}")
        tests_value = row["tests"].strip()
        if tests_value in ("", "-"):
            if status in ("verified", "partial"):
                errors.append(f"{loc}: status {status} requires a test anchor")
        else:
            for anchor in [item.strip() for item in tests_value.split(";") if item.strip()]:
                chunks = [chunk.strip() for chunk in anchor.split("::") if chunk.strip()]
                if len(chunks) < 2:
                    errors.append(
                        f"{loc}: test anchor must be path::symbol, got {anchor!r}"
                    )
                    continue
                rel, symbol_chunks = chunks[0], chunks[1:]
                parts = [
                    part
                    for chunk in symbol_chunks
                    for part in chunk.split(".")
                    if part
                ]
                target = resolve_inside(repo.root, rel)
                if target is None:
                    errors.append(f"{loc}: test path escapes repo: {rel}")
                elif not target.is_file():
                    errors.append(f"{loc}: test file not found: {rel}")
                elif not python_symbol_exists(target, parts, py_cache):
                    errors.append(
                        f"{loc}: test symbol {'::'.join(symbol_chunks)} "
                        f"not found in {rel}"
                    )
        premises = row["premises"].strip()
        if not premises or premises == "-":
            errors.append(
                f"{loc}: premises must be non-empty (use 'none' if unconditional)"
            )
    for base_name in ("model", "training"):
        base = repo.root / base_name
        if not base.is_dir():
            continue
        for source in sorted(base.rglob("*.py")):
            try:
                text = source.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel = source.relative_to(repo.root).as_posix()
            for match in CLAIM_TAG_RE.finditer(text):
                if match.group(1) not in known_ids:
                    errors.append(
                        f"{rel}: math-claim tag {match.group(1)!r} not in math/claims.md"
                    )
    if strict:
        known_sections = {section.sec for section in repo.sections()}
        for base_name in ("model", "training"):
            base = repo.root / base_name
            if not base.is_dir():
                continue
            for source in sorted(base.rglob("*.py")):
                try:
                    lines = source.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                rel = source.relative_to(repo.root).as_posix()
                for line_number, line in enumerate(lines, 1):
                    for match in SEC_TOKEN_RE.finditer(line):
                        if match.group(1) not in known_sections:
                            warnings.append(
                                f"unresolved math §{match.group(1)} reference "
                                f"in {rel}:{line_number}"
                            )
    return len(claim_rows), errors, warnings


def cmd_math_check(repo: Repo, args: argparse.Namespace) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    rows = repo.math_index_rows()
    selected = repo.normalize_sec(args.section) if args.section else None
    seen_targets: set[tuple[str, str]] = set()

    for row in rows:
        if selected and fold_text(row.sec) != fold_text(selected):
            continue
        key = (row.doc, row.sec)
        if key in seen_targets:
            warnings.append(f"duplicate section-index row §{row.sec}")
        seen_targets.add(key)
        anchors = markdown_anchors(repo.math_dir / f"{row.doc}.md")
        anchor_id = f"sec-{row.sec}"
        if anchor_id not in anchors:
            folded = {fold_text(anchor): anchor for anchor in anchors}
            folded_id = fold_text(anchor_id)
            if folded_id in folded:
                actual = folded[folded_id]
                errors.append(
                    f"anchor case mismatch §{row.sec}: index uses {anchor_id}, "
                    f"{row.doc}.md defines {actual}"
                )
            else:
                errors.append(
                    f"missing anchor {anchor_id} in math/{row.doc}.md "
                    f"(index line {row.line})"
                )

    if not selected:
        indexed_targets = {(row.doc, row.sec) for row in rows}
        for section in repo.sections():
            if (section.doc, section.sec) not in indexed_targets:
                warnings.append(
                    f"section anchor missing from section-index: "
                    f"§{section.sec} in math/{section.doc}.md:{section.line}"
                )
        for filename in ("math.md", "math/current-contract.md"):
            path = repo.root / filename
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            for doc, anchor in re.findall(
                r"\((?:\./)?(?:math/)?(active|dev|archive)\.md#sec-([^)]+)\)", text
            ):
                if f"sec-{anchor}" not in markdown_anchors(
                    repo.math_dir / f"{doc}.md"
                ):
                    errors.append(
                        f"broken link in {filename}: {doc}.md#sec-{anchor}"
                    )

    registered: set[str] = set()
    root_module = repo.lean_dir / "LeanMath.lean"
    if not selected and root_module.exists():
        root_text = root_module.read_text(encoding="utf-8")
        registered = set(
            re.findall(r"^import\s+(LeanMath\.[A-Za-z0-9_.]+)", root_text, re.M)
        )
        for module in sorted(registered):
            relative = Path(*module.split(".")).with_suffix(".lean")
            if not (repo.lean_dir / relative).is_file():
                errors.append(f"root import has no file: {module}")

    placeholders: list[str] = []
    unregistered: list[str] = []
    for path in repo.lean_files(include_scratch=False):
        rel = path.relative_to(repo.lean_dir / "LeanMath")
        module = "LeanMath." + ".".join(rel.with_suffix("").parts)
        if module not in registered:
            unregistered.append(str(path.relative_to(repo.root)))
        code = strip_lean_comments(path.read_text(encoding="utf-8"))
        for number, line in enumerate(code.splitlines(), 1):
            for match in re.finditer(r"\b(sorry|admit|axiom)\b", line):
                placeholders.append(
                    f"{path.relative_to(repo.root)}:{number}: {match.group(1)}"
                )
    if not selected:
        for item in placeholders:
            errors.append(f"executable Lean placeholder or axiom: {item}")
        for item in unregistered:
            warnings.append(f"proof file not imported by LeanMath.lean: {item}")

    claims_checked = 0
    claims_errors = 0
    if not selected:
        claims_checked, claim_errors, claim_warnings = validate_claims(
            repo, registered, rows, strict=args.strict
        )
        claims_errors = len(claim_errors)
        errors.extend(claim_errors)
        warnings.extend(claim_warnings)

    payload = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checked_index_rows": len(seen_targets),
        "document_anchors": 0 if selected else len(repo.sections()),
        "lean_files_scanned": 0 if selected else len(repo.lean_files()),
        "claims_checked": claims_checked,
        "claims_errors": claims_errors,
    }
    if args.json or args.jq:
        emit_json(payload, args)
    else:
        scope = f" §{selected}" if selected else " all math links and Lean sources"
        print(f"check scope:{scope}")
        if claims_checked:
            print(f"claims: {claims_checked} rows checked")
        print(f"errors: {len(errors)}; warnings: {len(warnings)}")
        for item in errors:
            print(f"ERROR: {item}")
        for item in warnings:
            print(f"WARN: {item}")
        if not errors:
            print("OK: selected anchors and required files passed")
    if args.strict and warnings:
        return 1
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# Experiment commands
# ---------------------------------------------------------------------------


def markdown_files(repo: Repo) -> list[Path]:
    files: list[Path] = []
    for base in (repo.docs_dir, repo.experiments_dir):
        if base.is_dir():
            files.extend(sorted(base.rglob("*.md")))
    return files


def full_text_matches(
    repo: Repo, terms: list[str], args: argparse.Namespace
) -> list[tuple[str, int, str]]:
    if not terms:
        return []
    paths = [
        str(base.relative_to(repo.root))
        for base in (repo.docs_dir, repo.experiments_dir)
        if base.is_dir()
    ]
    if not paths:
        return []

    def excluded(rel: str) -> bool:
        return (
            not getattr(args, "include_index", False)
            and rel.startswith("docs/experiments/experiment-index/")
        )

    candidates = None
    if rg_enabled(args):
        candidates = rg_json_matches(paths, args.query, repo.root, globs=["*.md"])
    matches: list[tuple[str, int, str]] = []
    if candidates is not None:
        for path, number, text in candidates:
            if excluded(path):
                continue
            if all(term in fold_text(text) for term in terms):
                matches.append((path, number, text))
    else:
        for path in markdown_files(repo):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            rel = path.relative_to(repo.root).as_posix()
            if excluded(rel):
                continue
            for number, line in enumerate(lines, 1):
                if all(term in fold_text(line) for term in terms):
                    matches.append((rel, number, line))
    matches.sort(key=lambda item: (item[0], item[1]))
    exp_matches = [item for item in matches if item[0].startswith("experiments/")]
    doc_matches = [item for item in matches if not item[0].startswith("experiments/")]
    exp_matches.sort(key=lambda item: item[1])
    exp_matches.sort(key=lambda item: item[0], reverse=True)
    matches = exp_matches + doc_matches
    return matches[: args.limit]


def cmd_exp_status(repo: Repo, args: argparse.Namespace) -> int:
    rows = repo.rows()
    experiments = repo.experiments()
    directions = repo.directions()
    counts = Counter(row.direction for row in rows)
    non_placeholder = [item for item in experiments if not item.placeholder]
    verdicts = Counter(item.verdict or "未标注" for item in non_placeholder)
    placeholder_experiments = len(experiments) - len(non_placeholder)
    dates = sorted(row.date for row in rows if row.date)
    local_dirs = repo.local_dirs()
    local_exists = repo.experiments_dir.is_dir()
    readmes = (
        sum(
            1
            for name in local_dirs
            if (repo.experiments_dir / name / "README.md").is_file()
        )
        if local_exists
        else 0
    )
    indexed_keys = {item.key for item in experiments}
    unindexed = sorted(set(local_dirs) - indexed_keys) if local_exists else []
    payload = {
        "root": str(repo.root),
        "index_pages": len(directions),
        "indexed_rows": len(rows),
        "unique_experiments": len(experiments),
        "placeholder_rows": sum(1 for row in rows if row.placeholder),
        "placeholder_experiments": placeholder_experiments,
        "date_range": {
            "earliest": dates[0] if dates else "",
            "latest": dates[-1] if dates else "",
        },
        "verdict_counts": dict(verdicts.most_common()),
        "directions": [
            {
                "slug": item.slug,
                "title": item.title,
                "declared_count": item.declared_count,
                "rows": counts.get(item.slug, 0),
            }
            for item in directions
        ],
        "local": {
            "experiments_dir": local_exists,
            "experiment_dirs": len(local_dirs),
            "readmes": readmes,
            "unindexed_dirs": len(unindexed),
            "unindexed_examples": unindexed[:10],
            "unindexed_list": unindexed,
        },
        "entry_docs": {
            "current_status": "docs/experiments/current-status.md",
            "findings": "docs/experiments/findings.md",
            "experiment_index": "docs/experiments/experiment-index/README.md",
        },
    }
    if args.json or args.jq:
        return emit_json(payload, args)
    print(f"root: {repo.root}")
    print(f"index pages: {len(directions)}")
    print(f"indexed rows: {len(rows)}")
    print(
        f"unique experiments: {len(experiments)} "
        f"(placeholder rows: {payload['placeholder_rows']}, "
        f"placeholder experiments: {placeholder_experiments})"
    )
    if local_exists:
        print(
            f"local experiments: {len(local_dirs)} dirs / {readmes} READMEs "
            f"(unindexed dirs: {len(unindexed)})"
        )
        if unindexed:
            print(f"  unindexed: {', '.join(unindexed)}")
    else:
        print("local experiments: experiments/ not present")
    if dates:
        print(f"date range: {dates[0]} .. {dates[-1]}")
    print("verdicts (non-placeholder):")
    for verdict, count in verdicts.most_common():
        print(f"  {verdict}: {count}")
    print("directions:")
    for item in directions:
        print(
            f"  {item.slug}: {counts.get(item.slug, 0)} rows "
            f"(declared {item.declared_count})"
        )
    return 0


def cmd_exp_find(repo: Repo, args: argparse.Namespace) -> int:
    terms = [fold_text(term) for term in args.query]
    compact_terms = ["".join(term.split()) for term in terms]
    indexed_pool = repo.experiments()
    local_pool = repo.local_experiments()

    def search(
        pool: list[Experiment], offset: int = 0
    ) -> tuple[list[Experiment], list[tuple[int, int, Experiment]]]:
        exact: list[Experiment] = []
        partial: list[tuple[int, int, Experiment]] = []
        for order, experiment in enumerate(pool):
            if args.direction and args.direction not in experiment.directions:
                continue
            if args.date and not experiment.date.startswith(args.date):
                continue
            if args.status:
                status_text = fold_text(f"{experiment.status} {experiment.verdict}")
                if fold_text(args.status) not in status_text:
                    continue
            haystack = fold_text(
                " ".join(
                    [
                        experiment.key,
                        experiment.cid,
                        experiment.date,
                        experiment.title,
                        experiment.status,
                        experiment.verdict,
                        " ".join(experiment.directions),
                    ]
                )
            )
            compact = "".join(haystack.split())
            matched = sum(
                1
                for term, compact_term in zip(terms, compact_terms)
                if term in haystack or (compact_term and compact_term in compact)
            )
            if matched == len(terms):
                exact.append(experiment)
            elif len(terms) > 1 and matched > 0:
                partial.append((matched, offset + order, experiment))
        return exact, partial

    used_local_fallback = False
    if getattr(args, "include_unindexed", False):
        combined = sorted(
            indexed_pool + local_pool,
            key=lambda item: (item.date, item.key),
            reverse=True,
        )
        exact, partial = search(combined)
    else:
        exact, partial = search(indexed_pool)
    if not getattr(args, "include_unindexed", False) and not exact and not partial and args.query:
        local_exact, local_partial = search(local_pool)
        if local_exact or local_partial:
            exact, partial = local_exact, local_partial
            used_local_fallback = True
    if exact:
        results = exact[: args.limit]
    else:
        partial.sort(key=lambda item: (-item[0], item[1]))
        results = [item for _, _, item in partial[: args.limit]]
        if results:
            print(
                "No experiment matched all terms; showing partial index matches.",
                file=sys.stderr,
            )
    if used_local_fallback:
        print(
            "No indexed experiment matched; showing local unindexed experiment(s).",
            file=sys.stderr,
        )
    full_matches: list[tuple[str, int, str]] = []
    if args.full_text:
        full_matches = full_text_matches(repo, terms, args)
    if args.json or args.jq:
        payload = {
            "matches": [repo.experiment_payload(item) for item in results],
            "full_text": [
                {
                    "path": path,
                    "line": number,
                    "text": snippet_text(text, args.snippet_chars),
                }
                for path, number, text in full_matches
            ],
            "partial": not bool(exact) and bool(results),
        }
        emit_json(payload, args)
        return 0 if results or full_matches else 1
    if not results:
        if args.full_text:
            print("No matching experiment in index.")
        else:
            print("No matching experiment. Try `find --full-text`.")
    else:
        for experiment in results:
            tag = experiment.verdict or (
                "—"
                if experiment.status in ("", "—", "-")
                else experiment.status[:40]
            )
            local = "" if experiment.indexed else " [local-unindexed]"
            print(
                f"{experiment.cid or experiment.key}\t{experiment.date}\t"
                f"[{tag}]\t{experiment.title}\t"
                f"[{', '.join(experiment.directions)}]{local}"
            )
    if args.full_text:
        print("\n-- full-text matches --")
        if full_matches:
            for path, number, text in full_matches:
                print(
                    f"{path}:{number}: {snippet_text(text, args.snippet_chars)}"
                )
        else:
            print("(none)")
    return 0 if results or full_matches else 1


def cmd_exp_get(repo: Repo, args: argparse.Namespace) -> int:
    matches = repo.find_experiments(
        args.experiment, include_unindexed=getattr(args, "include_unindexed", False)
    )
    if not matches:
        print(f"Experiment not found: {args.experiment}", file=sys.stderr)
        return 1
    if len(matches) > 1 and not args.all:
        print("Ambiguous experiment prefix; candidates:", file=sys.stderr)
        for item in matches[:30]:
            print(
                f"  {item.cid or item.key} ({item.key}) {item.title}",
                file=sys.stderr,
            )
        return 2
    if args.json or args.jq:
        return emit_json([repo.experiment_payload(item) for item in matches], args)
    for experiment in matches:
        readme_path = repo.root / experiment.readme if experiment.readme else None
        exists = bool(readme_path and readme_path.is_file())
        if exists:
            print(f"# {experiment.readme}")
        else:
            print(f"# {experiment.key} (README missing)")
        print(
            f"{experiment.cid or experiment.key}\t{experiment.date}\t"
            f"[{experiment.verdict or '—'}]\t{experiment.title}"
        )
        if not experiment.indexed:
            print("index: local-unindexed (not in experiment-index)")
        print(f"directions: {', '.join(experiment.directions)}")
        if experiment.status and experiment.status not in ("—", "-"):
            print(f"status: {experiment.status}")
        if not exists:
            directory = repo.experiments_dir / experiment.key
            if directory.is_dir():
                entries = sorted(path.name for path in directory.iterdir())[:10]
                print(f"directory entries: {', '.join(entries)}")
            continue
        lines = readme_path.read_text(encoding="utf-8").splitlines()
        chunk, truncated = truncate_lines(lines, args.max_lines, args.max_chars)
        print()
        print("\n".join(chunk))
        if truncated:
            if args.max_chars > 0:
                limit = (
                    f"{args.max_lines} lines / {args.max_chars} chars"
                    if args.max_lines > 0
                    else f"{args.max_chars} chars"
                )
                print(
                    f"\n... truncated at {limit}; rerun with --max-lines 0 "
                    "--max-chars 0 for the full README."
                )
            else:
                print(
                    f"\n... truncated at {args.max_lines} lines; rerun with "
                    "--max-lines 0 for the full README."
                )
    return 0


def route_experiment(
    repo: Repo, experiment: Experiment, args: argparse.Namespace
) -> dict[str, object]:
    readme_path = repo.root / experiment.readme if experiment.readme else None
    text = (
        readme_path.read_text(encoding="utf-8")
        if readme_path and readme_path.is_file()
        else ""
    )
    section_index = repo.section_index()
    refs: set[tuple[str, str]] = set()
    for match in MATH_LINK_RE.finditer(text):
        refs.add((match.group(1), match.group(2)))
    for match in SEC_TOKEN_RE.finditer(text):
        sec = match.group(1).rstrip(".,);")
        if "." in sec and sec in section_index:
            refs.add((section_index[sec]["doc"], sec))
    math_sections = []
    for doc, sec in sorted(
        refs, key=lambda item: (DOC_ORDER.get(item[0], 9), item[1])
    ):
        info = section_index.get(sec)
        actual_doc = info["doc"] if info else doc
        math_sections.append(
            {
                "sec": sec,
                "doc": actual_doc,
                "title": info["title"] if info else "",
                "status": info["status"] if info else "",
                "indexed": bool(info),
                "anchor_ok": sec in repo.anchors(actual_doc),
            }
        )
    lean_files = repo.lean_files()
    lean_by_name = {
        path.name: path.relative_to(repo.root).as_posix() for path in lean_files
    }
    lean_references: set[str] = set()
    for module in LEAN_MODULE_RE.findall(text):
        lean_references.add(
            "lean-math/" + "/".join(module.split(".")) + ".lean"
        )
    for candidate in LEAN_PATH_RE.findall(text):
        cleaned = candidate.lstrip("./")
        found = ""
        for path in (
            cleaned,
            f"lean-math/{cleaned}",
            f"lean-math/LeanMath/{cleaned}",
        ):
            if (repo.root / path).is_file():
                found = path
                break
        if not found:
            found = lean_by_name.get(Path(cleaned).name, "")
        if found:
            lean_references.add(found)
        elif cleaned.startswith("LeanMath/"):
            lean_references.add(f"lean-math/{cleaned}")
        else:
            lean_references.add(cleaned)
    rel_paths = [path.relative_to(repo.root).as_posix() for path in lean_files]
    needles = []
    for item in math_sections:
        needles.extend([f"§{item['sec']}", f"sec-{item['sec']}"])
    if experiment.cid:
        needles.append(experiment.cid)
    mentions: list[tuple[str, int, str]] = []
    if needles and rel_paths:
        candidates = None
        if rg_enabled(args):
            candidates = rg_json_matches(rel_paths, needles, repo.root)
        if candidates is not None:
            for path, number, line in candidates:
                mentions.append((path, number, line))
        else:
            for path, rel in zip(lean_files, rel_paths):
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except UnicodeDecodeError:
                    continue
                for number, line in enumerate(lines, 1):
                    if any(
                        needle.casefold() in fold_text(line) for needle in needles
                    ):
                        mentions.append((rel, number, line))
    max_mentions = getattr(args, "max_mentions", 40)
    context_chars = getattr(args, "context_chars", 300)
    filtered_mentions = []
    seen_mentions: set[tuple[str, int]] = set()
    for path, number, line in sorted(mentions):
        if (path, number) in seen_mentions:
            continue
        folded = fold_text(line)
        reason = ""
        for item in math_sections:
            sec = fold_text(item["sec"])
            if f"§{sec}" in folded or f"sec-{sec}" in folded:
                reason = f"sec:{item['sec']}"
                break
        if not reason and experiment.cid and fold_text(experiment.cid) in folded:
            reason = f"cid:{experiment.cid}"
        if not reason:
            continue
        seen_mentions.add((path, number))
        context = line.strip()
        if context_chars > 0:
            context = context[:context_chars]
        filtered_mentions.append(
            {
                "path": path,
                "line": number,
                "context": context,
                "reason": reason,
            }
        )
        if max_mentions > 0 and len(filtered_mentions) >= max_mentions:
            break
    code_paths = sorted(
        {
            path
            for path in CODE_PATH_RE.findall(text)
            if (repo.root / path).exists()
        }
    )
    direction_titles = {item.slug: item.title for item in repo.directions()}
    first_sec = math_sections[0]["sec"] if math_sections else None
    directory = repo.experiments_dir / experiment.key
    payload = {
        "experiment": repo.experiment_payload(experiment),
        "readme": experiment.readme,
        "math_sections": math_sections,
        "lean": {
            "references": [
                {
                    "path": path,
                    "exists": (repo.root / path).is_file(),
                }
                for path in sorted(lean_references)
            ],
            "mentions": filtered_mentions,
        },
        "code": code_paths,
        "raw": repo.raw_files(experiment.key),
        "directions": [
            {"slug": slug, "title": direction_titles.get(slug, "")}
            for slug in experiment.directions
        ],
        "commands": {
            "read": (
                f"{python_cmd()} {TOOL_PATH} exp get "
                f"{experiment.cid or experiment.key}"
            ),
            "check": (
                f"{python_cmd()} .trae/skills/jepa-experiment-loop/scripts/"
                "experiment_ops.py "
                f"check --experiment experiments/{experiment.key}"
            )
            if directory.is_dir()
            else None,
            "math_get": (
                f"{python_cmd()} {TOOL_PATH} math get {first_sec}"
                if first_sec
                else None
            ),
        },
    }
    return payload


def cmd_exp_route(repo: Repo, args: argparse.Namespace) -> int:
    matches = repo.find_experiments(
        args.experiment, include_unindexed=getattr(args, "include_unindexed", False)
    )
    if not matches:
        print(f"Experiment not found: {args.experiment}", file=sys.stderr)
        return 1
    if len(matches) > 1:
        exact = [
            item
            for item in matches
            if item.key.lower() == args.experiment.strip().lower()
            or (item.cid and item.cid.lower() == args.experiment.strip().lower())
        ]
        if len(exact) != 1:
            print("Ambiguous experiment prefix; candidates:", file=sys.stderr)
            for item in matches[:30]:
                print(
                    f"  {item.cid or item.key} ({item.key}) {item.title}",
                    file=sys.stderr,
                )
            return 2
        matches = exact
    experiment = matches[0]
    payload = route_experiment(repo, experiment, args)
    if args.json or args.jq:
        return emit_json(payload, args)
    info = payload["experiment"]
    print(f"{info['id']} — {info['title']}")
    print(
        f"date: {info['date']} | verdict: {info['verdict'] or '—'} | "
        f"directions: {', '.join(info['directions'])}"
    )
    if not info.get("indexed", True):
        print("index: local-unindexed (not in experiment-index)")
    print(
        f"readme: {info['readme'] or '(none)'} "
        f"({'exists' if info['readme_exists'] else 'missing'})"
    )
    print("\nMath sections:")
    sections = payload["math_sections"]
    if sections:
        for item in sections:
            flags = []
            if not item["indexed"]:
                flags.append("unindexed")
            if not item["anchor_ok"]:
                flags.append("anchor-missing")
            suffix = f" ({', '.join(flags)})" if flags else ""
            print(
                f"  §{item['sec']}\t{item['doc']}.md#{item['sec']}\t"
                f"[{item['status'] or '未标注'}]\t{item['title']}{suffix}"
            )
    else:
        print("  none detected in README")
    lean = payload["lean"]
    print("\nLean references:")
    if lean["references"]:
        for item in lean["references"]:
            print(f"  {item['path']}{'' if item['exists'] else ' (missing)'}")
    else:
        print("  none detected in README")
    print("\nLean mentions:")
    if lean["mentions"]:
        for item in lean["mentions"]:
            print(
                f"  {item['path']}:{item['line']} [{item['reason']}] "
                f"{item['context']}"
            )
    else:
        print("  none found")
    print("\nCode paths named in README:")
    if payload["code"]:
        for path in payload["code"]:
            print(f"  {path}")
    else:
        print("  none detected")
    raw = payload["raw"]
    print(
        f"\nRaw files: {raw['count']}"
        + (f" (showing {len(raw['files'])})" if raw["truncated"] else "")
    )
    for path in raw["files"][:10]:
        print(f"  {path}")
    if raw["count"] > 10:
        print(f"  ... ({raw['count'] - 10} more)")
    print("\nNext commands:")
    for name, command in payload["commands"].items():
        if command:
            print(f"  {name}: {command}")
    return 0


def check_markdown_links(repo: Repo, errors: list[str]) -> None:
    files = [repo.root / "Experiments.md"]
    if repo.docs_dir.is_dir():
        files.extend(sorted(repo.docs_dir.glob("*.md")))
    if repo.index_dir.is_dir():
        files.extend(sorted(repo.index_dir.glob("*.md")))

    def check_href(path: Path, href: str) -> None:
        if href.startswith(("http://", "https://", "mailto:", "#", "file://")):
            return
        target = href.split("#", 1)[0]
        if not target or target.startswith("/"):
            return
        resolved = (path.parent / target).resolve()
        try:
            relative = resolved.relative_to(repo.root).as_posix()
        except ValueError:
            errors.append(
                f"link escapes repo in {path.relative_to(repo.root)}: {href}"
            )
            return
        if relative.startswith("experiments/") and not repo.experiments_dir.is_dir():
            return
        if not resolved.exists():
            errors.append(
                f"broken link in {path.relative_to(repo.root)}: {href}"
            )

    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            check_href(path, match.group(2).strip())
        for line in text.splitlines():
            match = REF_DEF_LINE_RE.match(line.strip())
            if match:
                check_href(path, match.group(2).strip())


def cmd_exp_check(repo: Repo, args: argparse.Namespace) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    directions = repo.directions()
    if args.direction and args.direction not in {item.slug for item in directions}:
        errors.append(f"unknown direction: {args.direction}")
    selected = [
        item
        for item in directions
        if not args.direction or item.slug == args.direction
    ]
    rows = repo.rows()
    rows_by_direction = Counter(row.direction for row in rows)
    for direction in selected:
        actual = rows_by_direction.get(direction.slug, 0)
        if direction.declared_count and direction.declared_count != actual:
            warnings.append(
                f"direction {direction.slug}: README declares "
                f"{direction.declared_count}, page has {actual} rows"
            )
        if actual == 0:
            warnings.append(f"direction {direction.slug}: no table rows found")
    for bad in repo.bad_rows():
        if args.direction and bad["direction"] != args.direction:
            continue
        errors.append(
            f"malformed row in {bad['page']}:{bad['line']} "
            f"({bad['columns']} columns): {bad['preview']}"
        )
    seen_rows: set[tuple[str, str, str]] = set()
    checked_rows = 0
    for row in rows:
        if args.direction and row.direction != args.direction:
            continue
        checked_rows += 1
        key = (row.direction, row.key, row.date)
        if key in seen_rows:
            warnings.append(
                f"duplicate row in {row.page}:{row.line}: {row.key} ({row.date})"
            )
        seen_rows.add(key)
        if not row.placeholder:
            if not row.target.startswith("experiments/") or not row.target.endswith(
                "README.md"
            ):
                errors.append(
                    f"unexpected experiment link in {row.page}:{row.line}: {row.href}"
                )
            elif repo.experiments_dir.is_dir() and not (
                repo.root / row.target
            ).is_file():
                warnings.append(
                    f"missing README for indexed row {row.key}: "
                    f"{row.page}:{row.line}"
                )
        other_links, other_problems = repo.resolve_other_links(row)
        for problem in other_problems:
            errors.append(problem)
        for _, href in other_links:
            if href.startswith(("http://", "https://", "#")):
                continue
            if not (repo.index_dir / href).resolve().exists():
                errors.append(
                    f"broken other-direction link in {row.page}:{row.line}: {href}"
                )
    check_markdown_links(repo, errors)
    local_dirs = repo.local_dirs()
    experiments = repo.experiments()
    unindexed: list[str] = []
    missing_local: list[str] = []
    if repo.experiments_dir.is_dir():
        indexed_keys = {item.key for item in experiments}
        local_set = set(local_dirs)
        unindexed = sorted(local_set - indexed_keys)
        missing_local = sorted(indexed_keys - local_set)
        if not args.direction:
            if unindexed:
                warnings.append(
                    f"{len(unindexed)} local experiment dirs not in experiment-index "
                    f"(e.g. {', '.join(unindexed[:5])})"
                )
            if missing_local:
                warnings.append(
                    f"{len(missing_local)} indexed experiments have no local directory "
                    f"(e.g. {', '.join(missing_local[:5])})"
                )
    direction_counts = {
        item.slug: {
            "declared": item.declared_count,
            "actual": rows_by_direction.get(item.slug, 0),
        }
        for item in selected
    }
    payload = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "directions_checked": len(selected),
        "rows_checked": checked_rows,
        "experiments_indexed": len(experiments),
        "local_experiment_dirs": (
            len(local_dirs) if repo.experiments_dir.is_dir() else None
        ),
        "unindexed_dirs": unindexed,
        "missing_local_dirs": missing_local,
        "direction_counts": direction_counts,
    }
    if args.json or args.jq:
        emit_json(payload, args)
    else:
        scope = (
            f" direction {args.direction}"
            if args.direction
            else " all experiment-index pages"
        )
        print(f"check scope:{scope}")
        print(f"errors: {len(errors)}; warnings: {len(warnings)}")
        for item in errors:
            print(f"ERROR: {item}")
        for item in warnings:
            print(f"WARN: {item}")
        if not errors:
            print("OK: experiment index rows and links passed")
    if args.strict and warnings:
        return 1
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# Audit command (token / size analysis)
# ---------------------------------------------------------------------------


def audit_files(repo: Repo, include_volumes: bool) -> list[tuple[str, Path]]:
    groups = list(AUDIT_GROUPS)
    if include_volumes:
        groups.extend(AUDIT_VOLUMES)
    files: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for group, patterns in groups:
        for pattern in patterns:
            for path in sorted(repo.root.glob(pattern)):
                if not path.is_file() or path in seen:
                    continue
                seen.add(path)
                files.append((group, path))
    return files


def hygiene_doc_issues(repo: Repo, files: list[tuple[str, Path]]) -> list[str]:
    hygiene_path = repo.root / "scripts" / "check_repo_hygiene.py"
    if not hygiene_path.is_file():
        return ["scripts/check_repo_hygiene.py not found; cannot run --check"]
    spec = importlib.util.spec_from_file_location(
        "_jepa_check_repo_hygiene", hygiene_path
    )
    if spec is None or spec.loader is None:
        return ["cannot load scripts/check_repo_hygiene.py"]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = repo.root
    issues, _, _ = module.audit_docs([path for _, path in files])
    return issues


def cmd_audit(repo: Repo, args: argparse.Namespace) -> int:
    files = audit_files(repo, args.include_volumes)
    if args.group:
        wanted = {name.strip() for name in args.group.split(",") if name.strip()}
        files = [(group, path) for group, path in files if group in wanted]
    records: list[dict[str, object]] = []
    longest: list[dict[str, object]] = []
    group_stats: dict[str, dict[str, int]] = {}
    for group, path in files:
        rel = path.relative_to(repo.root).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        max_len = 0
        max_no = 0
        for number, line in enumerate(lines, 1):
            length = len(line)
            if length > max_len:
                max_len = length
                max_no = number
            if length >= 120:
                longest.append(
                    {
                        "path": rel,
                        "line": number,
                        "chars": length,
                        "preview": line.strip()[:120],
                    }
                )
        table_lines = [
            line
            for line in lines
            if line.startswith("|") and not SEPARATOR_ROW_RE.match(line.strip())
        ]
        data_rows = max(0, len(table_lines) - 1) if table_lines else 0
        row_lens = [len(line) for line in table_lines[1:]] if table_lines else []
        record = {
            "path": rel,
            "group": group,
            "chars": len(text),
            "lines": len(lines),
            "tokens_est": estimate_tokens(text),
            "max_line": max_len,
            "max_line_no": max_no,
            "table_rows": data_rows,
            "avg_row_chars": round(sum(row_lens) / len(row_lens), 1)
            if row_lens
            else 0,
            "max_row_chars": max(row_lens) if row_lens else 0,
        }
        records.append(record)
        stats = group_stats.setdefault(
            group, {"files": 0, "chars": 0, "tokens_est": 0, "table_rows": 0}
        )
        stats["files"] += 1
        stats["chars"] += record["chars"]
        stats["tokens_est"] += record["tokens_est"]
        stats["table_rows"] += record["table_rows"]
    longest.sort(key=lambda item: (-item["chars"], item["path"], item["line"]))
    longest = longest[: args.top]
    total_chars = sum(record["chars"] for record in records)
    total_tokens = sum(record["tokens_est"] for record in records)
    payload = {
        "root": str(repo.root),
        "files_checked": len(records),
        "totals": {
            "chars": total_chars,
            "tokens_est": total_tokens,
        },
        "groups": [
            {
                "group": group,
                "files": stats["files"],
                "chars": stats["chars"],
                "tokens_est": stats["tokens_est"],
                "table_rows": stats["table_rows"],
            }
            for group, stats in group_stats.items()
        ],
        "files": records,
        "longest_lines": longest,
    }
    hygiene: list[str] = []
    if getattr(args, "check", False):
        hygiene = hygiene_doc_issues(repo, files)
        payload["hygiene_issues"] = hygiene
    if args.json or args.jq:
        emit_json(payload, args)
        return 1 if hygiene else 0
    print(f"root: {repo.root}")
    print(
        f"audited files: {len(records)} | chars: {total_chars} | "
        f"tokens_est: {total_tokens}"
    )
    print("\ngroups:")
    print(f"  {'group':12s} {'files':>5s} {'chars':>9s} {'tokens':>9s} {'rows':>6s}")
    for item in payload["groups"]:
        print(
            f"  {item['group']:12s} {item['files']:5d} {item['chars']:9d} "
            f"{item['tokens_est']:9d} {item['table_rows']:6d}"
        )
    print("\nfiles:")
    print(
        f"  {'chars':>7s} {'lines':>5s} {'maxln':>5s} {'rows':>5s} "
        f"{'rowavg':>6s} {'tokens':>7s}  path"
    )
    for record in sorted(records, key=lambda item: (-item["chars"], item["path"])):
        print(
            f"  {record['chars']:7d} {record['lines']:5d} "
            f"{record['max_line']:5d} {record['table_rows']:5d} "
            f"{record['avg_row_chars']:6.1f} {record['tokens_est']:7d}  "
            f"{record['path']}"
        )
    print(f"\nlongest lines (top {len(longest)}):")
    for item in longest:
        print(
            f"  {item['path']}:{item['line']} ({item['chars']} chars) "
            f"{item['preview']}"
        )
    if getattr(args, "check", False):
        print(f"\nhygiene check: {len(hygiene)} issue(s)")
        for item in hygiene:
            print(f"  {item}")
    return 1 if hygiene else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_flags(parser: argparse.ArgumentParser, suppress: bool) -> None:
    parser.add_argument(
        "--root",
        default=argparse.SUPPRESS if suppress else None,
        help="JEPA repository root",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if suppress else False,
        help="emit structured output",
    )
    parser.add_argument(
        "--jq",
        metavar="EXPR",
        default=argparse.SUPPRESS if suppress else None,
        help="filter JSON output through jq (implies --json)",
    )
    parser.add_argument(
        "--no-rg",
        action="store_true",
        default=argparse.SUPPRESS if suppress else False,
        help="disable ripgrep acceleration",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_flags(parser, suppress=False)
    domain = parser.add_subparsers(dest="domain", required=True)

    math = domain.add_parser("math", help="math repository navigation and checks")
    add_flags(math, suppress=True)
    math_sub = math.add_subparsers(dest="command", required=True)

    p = math_sub.add_parser("status", help="summarize section and proof inventory")
    add_flags(p, suppress=True)
    p.set_defaults(func=cmd_math_status)

    p = math_sub.add_parser(
        "find",
        help="search indexed and unindexed sections; fallback to partial matches",
    )
    add_flags(p, suppress=True)
    p.add_argument("query", nargs="+")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--status", help="filter by status substring (现行/DEV/归档/混合/unindexed)")
    p.add_argument(
        "--doc",
        choices=("active", "dev", "archive", "current-contract"),
        help="restrict to one math document",
    )
    p.add_argument("--full-text", action="store_true")
    p.add_argument(
        "--snippet-chars",
        type=int,
        default=300,
        help="full-text snippet length; 0 means unlimited",
    )
    p.set_defaults(func=cmd_math_find)

    p = math_sub.add_parser(
        "get", help="read one stable section by number or anchor"
    )
    add_flags(p, suppress=True)
    p.add_argument("section")
    p.add_argument("--max-lines", type=int, default=220, help="0 means unlimited")
    p.add_argument(
        "--max-chars", type=int, default=0, help="0 means unlimited (token guard)"
    )
    p.add_argument("--all", action="store_true", help="show all prefix matches")
    p.add_argument(
        "--doc", choices=DOCS, help="select document when § number exists in multiple volumes"
    )
    p.set_defaults(func=cmd_math_get)

    p = math_sub.add_parser(
        "route", help="route a section to Lean proofs and code paths"
    )
    add_flags(p, suppress=True)
    p.add_argument("section")
    p.add_argument(
        "--doc", choices=DOCS, help="select document when § number exists in multiple volumes"
    )
    p.set_defaults(func=cmd_math_route)

    p = math_sub.add_parser(
        "lean", help="search Lean declarations and source lines"
    )
    add_flags(p, suppress=True)
    p.add_argument("query", nargs="+")
    p.add_argument("--theorems", action="store_true")
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(func=cmd_math_lean)

    p = math_sub.add_parser(
        "check", help="validate anchors, imports, and proof placeholders"
    )
    add_flags(p, suppress=True)
    p.add_argument("--section", help="only check this section-index row")
    p.add_argument("--strict", action="store_true", help="fail on warnings too")
    p.set_defaults(func=cmd_math_check)

    exp = domain.add_parser(
        "exp", help="experiment repository navigation and checks"
    )
    add_flags(exp, suppress=True)
    exp_sub = exp.add_subparsers(dest="command", required=True)

    p = exp_sub.add_parser(
        "status",
        help="summarize experiment index, directions, verdicts, and local coverage",
    )
    add_flags(p, suppress=True)
    p.set_defaults(func=cmd_exp_status)

    p = exp_sub.add_parser(
        "find",
        help="search experiment index rows; fallback to partial matches and full text",
    )
    add_flags(p, suppress=True)
    p.add_argument("query", nargs="*")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--direction", help="filter by direction slug")
    p.add_argument("--status", help="filter by status/verdict substring")
    p.add_argument("--date", help="filter by date prefix (YYYY-MM or YYYY-MM-DD)")
    p.add_argument("--full-text", action="store_true")
    p.add_argument(
        "--snippet-chars",
        type=int,
        default=300,
        help="full-text snippet length; 0 means unlimited",
    )
    p.add_argument(
        "--include-index",
        action="store_true",
        help="include experiment-index pages in full-text search",
    )
    p.add_argument(
        "--include-unindexed",
        action="store_true",
        help="include local experiment dirs missing from experiment-index",
    )
    p.set_defaults(func=cmd_exp_find)

    p = exp_sub.add_parser(
        "get", help="read one experiment README by C id, directory key, or prefix"
    )
    add_flags(p, suppress=True)
    p.add_argument("experiment")
    p.add_argument("--max-lines", type=int, default=220, help="0 means unlimited")
    p.add_argument(
        "--max-chars", type=int, default=0, help="0 means unlimited (token guard)"
    )
    p.add_argument("--all", action="store_true", help="show all prefix matches")
    p.add_argument(
        "--include-unindexed",
        action="store_true",
        help="include local unindexed dirs in ambiguity resolution",
    )
    p.set_defaults(func=cmd_exp_get)

    p = exp_sub.add_parser(
        "route", help="route an experiment to math sections, Lean, code, and raw files"
    )
    add_flags(p, suppress=True)
    p.add_argument("experiment")
    p.add_argument(
        "--max-mentions",
        type=int,
        default=40,
        help="maximum Lean mention rows to include",
    )
    p.add_argument(
        "--context-chars",
        type=int,
        default=300,
        help="context length per Lean mention; 0 means unlimited",
    )
    p.add_argument(
        "--include-unindexed",
        action="store_true",
        help="include local unindexed dirs in ambiguity resolution",
    )
    p.set_defaults(func=cmd_exp_route)

    p = exp_sub.add_parser(
        "check", help="validate index rows, links, direction pages, and local coverage"
    )
    add_flags(p, suppress=True)
    p.add_argument("--direction", help="only check this direction page")
    p.add_argument("--strict", action="store_true", help="fail on warnings too")
    p.set_defaults(func=cmd_exp_check)

    p = domain.add_parser(
        "audit", help="report size/token estimates and longest lines for entry/index docs"
    )
    add_flags(p, suppress=True)
    p.add_argument("--top", type=int, default=12, help="number of longest lines to show")
    p.add_argument(
        "--group", help="comma-separated audit groups to include (e.g. math_index,exp_index)"
    )
    p.add_argument(
        "--include-volumes",
        action="store_true",
        help="also include math active/dev/archive volumes",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="fail if check_repo_hygiene.py doc rules I1-I3 are violated",
    )
    p.set_defaults(func=cmd_audit)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = Repo.discover(args.root)
    if args.domain == "math":
        repo.require_math()
    elif args.domain == "exp":
        repo.require_exp()
    return args.func(repo, args)


if __name__ == "__main__":
    raise SystemExit(main())
