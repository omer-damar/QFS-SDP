"""Measure Python (radon), C/C++ and Java (lizard) code with the same kinds of metrics as NASA data.

C/C++ is the language of the NASA projects, so for C/C++ code the comparison with the NASA-trained
risk model is like for like; Java shares C's syntax for comments and branches, so its line counts
and McCabe complexity mean the same thing. Per function: lizard gives the extent and McCabe
complexity; line classes (code / comment / blank / code+comment) and Halstead counts come from
lizard's C-like tokens (operands = identifiers that are not keywords, numbers, string and char
literals; operators = every other non-blank, non-comment token: keywords, operators, punctuation).

Türkçe özet: NASA verisindeki her satır bir fonksiyonun (modülün) ölçüleridir. Burada aynı
ölçüleri kendi projemizin her fonksiyonu için radon aracıyla hesaplıyoruz: toplam satır, kod,
yorum ve boş satırlar, McCabe döngüsel karmaşıklığı ve Halstead ölçüleri. Ardından NASA verisiyle
eğitilen bir model, fonksiyonlarımızı "hata riskine" göre sıralıyor.

Mapping to the PROMISE metric names (per function / method):
    loc               total lines of the function (def line .. last line)
    v(g)              McCabe cyclomatic complexity (radon cc_visit)
    lOCode            source lines of code (radon raw: sloc)
    lOComment         comment-only lines + docstring lines (single_comments + multi)
    lOBlank           blank lines
    locCodeAndComment lines holding code and a trailing '#' comment (counted with tokenize)
Halstead measures (n1, n2, N1, N2, volume, difficulty, effort, bugs) are also reported, but radon
counts Python operators differently from the NASA McCabe IQ tool (values are much smaller), so
the risk model uses only the size and complexity metrics above.
"""

from __future__ import annotations

import ast
import io
import tokenize
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from radon.complexity import cc_rank, cc_visit
from radon.metrics import h_visit, h_visit_ast, mi_compute, mi_rank
from radon.raw import analyze
from radon.visitors import ComplexityVisitor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from qfs_sdp.data import DATASETS, load_dataset

RISK_FEATURES = ("loc", "v(g)", "lOCode", "lOComment", "lOBlank", "locCodeAndComment")
PY_EXT = {".py"}
C_EXT = {".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"}
JAVA_EXT = {".java"}
C_KEYWORDS = frozenset(
    "auto break case char const continue default do double else enum extern float for goto if "
    "inline int long register restrict return short signed sizeof static struct switch typedef "
    "union unsigned void volatile while bool true false class namespace new delete this template "
    "typename public private protected virtual friend operator try catch throw using nullptr "
    "const_cast static_cast dynamic_cast reinterpret_cast override final constexpr noexcept".split()
)
JAVA_KEYWORDS = frozenset(
    "abstract assert boolean break byte case catch char class const continue default do double "
    "else enum extends final finally float for goto if implements import instanceof int interface "
    "long native new package private protected public return short static strictfp super switch "
    "synchronized this throw throws transient try void volatile while true false null var record "
    "yield sealed permits".split()
)


SUPPORTED_EXT = PY_EXT | C_EXT | JAVA_EXT


def safe_relative_path(name: str) -> Path | None:
    """A file name from an upload or a zip as a safe relative path (no drive, no '..')."""
    parts = [
        part
        for part in name.replace("\\", "/").split("/")
        if part not in ("", ".", "..") and ":" not in part
    ]
    return Path(*parts) if parts else None


def write_sources(items: list[tuple[str, bytes]], dest: str | Path) -> list[Path]:
    """Write uploaded (name, content) pairs under dest; .zip archives are unpacked.

    Only Python, C/C++ and Java files are kept. Names are sanitised, so nothing is written
    outside dest. Returns the written files.
    """
    import io
    import zipfile

    dest = Path(dest)
    written = []

    def put(name: str, data: bytes) -> None:
        rel = safe_relative_path(name)
        if rel is None or rel.suffix.lower() not in SUPPORTED_EXT:
            return
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written.append(target)

    for name, data in items:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        put(info.filename, zf.read(info))
        else:
            put(name, data)
    return written


def language_of(path: str | Path) -> str | None:
    """'Python' | 'C/C++' | 'Java' from the file extension, None for other files."""
    ext = Path(path).suffix.lower()
    if ext in PY_EXT:
        return "Python"
    if ext in C_EXT:
        return "C/C++"
    if ext in JAVA_EXT:
        return "Java"
    return None


def _cc_rank(cc: int) -> str:
    return cc_rank(cc)


@dataclass
class FunctionMetrics:
    file: str
    name: str
    lineno: int
    metrics: dict


def _function_source(lines: list[str], lineno: int, endline: int) -> str:
    """The function's lines with the def line's indentation removed, so it parses on its own.

    textwrap.dedent is not enough: a multi-line string inside the function may have lines that
    start at column 0, and then dedent removes nothing. Each line loses at most the def line's
    indentation, which only changes whitespace inside such strings.
    """
    body = lines[lineno - 1 : endline]
    first = body[0]
    width = len(first) - len(first.lstrip(" 	"))
    out = []
    for line in body:
        lead = len(line) - len(line.lstrip(" 	"))
        out.append(line[min(lead, width) :])
    return "".join(out)


def _code_and_comment_lines(source: str) -> int:
    """Lines that hold code followed by a '#' comment (tokenize-based)."""
    count = 0
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT and tok.line[: tok.start[1]].strip():
            count += 1
    return count


def _fast_line_classes(source: str) -> tuple[int, int, int]:
    """(code, comment-only, blank) line counts from one tokenize pass.

    Used instead of radon's analyze for a function that holds a statement of hundreds of lines
    (a data table): analyze re-tokenises such a statement once per line and needs minutes.
    Docstring lines count as code here (radon counts them as comments).
    """
    code, comment = set(), set()
    skip = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            comment.add(tok.start[0])
        elif tok.type not in skip:
            code.update(range(tok.start[0], tok.end[0] + 1))
    blank = sum(1 for line in source.splitlines() if not line.strip())
    return len(code), len(comment - code), blank


def measure_source(source: str, file: str = "<string>") -> list[FunctionMetrics]:
    """Per-function metrics for one Python source text (methods are named Class.method)."""
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    # exact function extents from the AST (radon's endline can stop inside a multi-line string)
    ends = {
        n.lineno: n.end_lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    long_statements = [
        (n.lineno, n.end_lineno)
        for n in ast.walk(tree)
        if isinstance(n, ast.stmt)
        and not hasattr(n, "body")
        and n.end_lineno - n.lineno + 1 > LONG_STATEMENT_LINES
    ]
    out = []
    for block in cc_visit(source):
        if block.__class__.__name__ == "Class":
            continue  # its methods are reported on their own
        name = (
            f"{block.classname}.{block.name}" if getattr(block, "classname", None) else block.name
        )
        end = ends.get(block.lineno, block.endline)
        fsrc = _function_source(lines, block.lineno, end)
        if any(block.lineno <= a and b <= end for a, b in long_statements):
            n_code, n_comment, n_blank = _fast_line_classes(fsrc)
        else:
            raw = analyze(fsrc)
            n_code, n_comment, n_blank = raw.sloc, raw.single_comments + raw.multi, raw.blank
        hal = h_visit(fsrc).total
        out.append(
            FunctionMetrics(
                file=file,
                name=name,
                lineno=block.lineno,
                metrics={
                    "loc": end - block.lineno + 1,
                    "v(g)": block.complexity,
                    "lOCode": n_code,
                    "lOComment": n_comment,
                    "lOBlank": n_blank,
                    "locCodeAndComment": _code_and_comment_lines(fsrc),
                    "uniq_Op": hal.h1,
                    "uniq_Opnd": hal.h2,
                    "total_Op": hal.N1,
                    "total_Opnd": hal.N2,
                    "v": hal.volume,
                    "d": hal.difficulty,
                    "e": hal.effort,
                    "b": hal.bugs,
                    "cc_rank": cc_rank(block.complexity),
                },
            )
        )
    return out


def _c_token_kind(tok: str, keywords: frozenset = C_KEYWORDS) -> str:
    """'space' | 'comment' | 'directive' | 'operand' | 'operator' for one lizard C-like token."""
    if not tok.strip():
        return "space"
    if tok.startswith("//") or tok.startswith("/*") or tok.startswith("#"):
        return "comment" if not tok.startswith("#") else "directive"
    if tok[0] in "\"'" or tok[0].isdigit() or (tok[0] == "." and tok[1:2].isdigit()):
        return "operand"
    if (tok[0].isalpha() or tok[0] in "_$") and tok not in keywords:
        return "operand"
    return "operator"


def measure_c_source(
    source: str, file: str = "<string>", keywords: frozenset = C_KEYWORDS
) -> list[FunctionMetrics]:
    """Per-function metrics for C/C++ source (lizard extents + token-based line and Halstead).

    lizard picks its language reader from the file name, so Java code is measured by
    ``measure_java_source`` (a '.java' name and Java keywords).
    """
    import math

    import lizard
    from lizard_languages import CLikeReader

    lines = source.splitlines(keepends=True)
    info = lizard.analyze_file.analyze_source_code(file, source)
    out = []
    for fn in info.function_list:
        text = "".join(lines[fn.start_line - 1 : fn.end_line])
        code_lines, comment_lines = set(), set()
        ops, opnds = [], []
        line = 0
        for tok in CLikeReader.generate_tokens(text):
            kind = _c_token_kind(tok, keywords)
            span = range(line, line + tok.count("\n") + 1)
            if kind == "comment":
                comment_lines.update(span)
            elif kind in ("operand", "operator", "directive"):
                code_lines.update(span)
                (opnds if kind == "operand" else ops).append(tok)
            line += tok.count("\n")
        n_lines = fn.end_line - fn.start_line + 1
        all_lines = set(range(n_lines))
        h1, h2, n1, n2 = len(set(ops)), len(set(opnds)), len(ops), len(opnds)
        vocab, length = h1 + h2, n1 + n2
        volume = length * math.log2(vocab) if vocab > 1 else 0.0
        difficulty = (h1 / 2) * (n2 / h2) if h2 else 0.0
        out.append(
            FunctionMetrics(
                file=file,
                name=fn.name,
                lineno=fn.start_line,
                metrics={
                    "loc": n_lines,
                    "v(g)": fn.cyclomatic_complexity,
                    "lOCode": len(code_lines & all_lines),
                    "lOComment": len((comment_lines - code_lines) & all_lines),
                    "lOBlank": len(all_lines - code_lines - comment_lines),
                    "locCodeAndComment": len(code_lines & comment_lines & all_lines),
                    "uniq_Op": h1,
                    "uniq_Opnd": h2,
                    "total_Op": n1,
                    "total_Opnd": n2,
                    "v": volume,
                    "d": difficulty,
                    "e": volume * difficulty,
                    "b": volume / 3000,
                    "cc_rank": _cc_rank(fn.cyclomatic_complexity),
                },
            )
        )
    return out


def measure_java_source(source: str, file: str = "<string>.java") -> list[FunctionMetrics]:
    """Per-function metrics for Java source; methods are named Class.method (lizard: A::f)."""
    if not file.lower().endswith(".java"):
        file += ".java"  # lizard chooses the Java reader by extension
    out = measure_c_source(source, file, keywords=JAVA_KEYWORDS)
    for fm in out:
        fm.name = fm.name.replace("::", ".")
    return out


MEASURERS = {"Python": measure_source, "C/C++": measure_c_source, "Java": measure_java_source}


def python_files(paths: list[str | Path], root: str | Path = ".") -> list[tuple[Path, str]]:
    """(file, display name) for every Python, C/C++ and Java file in the given files or folders."""
    root = Path(root).resolve()
    found = []
    for p in paths:
        p = (root / p).resolve()
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            if language_of(f) is None:
                continue
            try:
                name = f.relative_to(root).as_posix()
            except ValueError:  # outside root: show the path as given
                name = f.as_posix()
            found.append((f, name))
    return found


def measure_tree(
    paths: list[str | Path], root: str | Path = ".", progress: Callable | None = None
) -> pd.DataFrame:
    """Per-function metrics for every Python, C/C++ and Java file in the given files or folders.

    progress(done, total, name) is called after each file (for a progress bar).
    """
    rows, skipped = [], []
    files = python_files(paths, root)
    for i, (f, name) in enumerate(files, 1):
        if progress:
            progress(i - 1, len(files), name)
        src = f.read_text(encoding="utf-8", errors="replace")
        lang = language_of(f)
        try:
            measured = MEASURERS[lang](src, name)
        except Exception as exc:  # e.g. Python 2 or broken syntax: skip the file, keep going
            skipped.append((name, f"{type(exc).__name__}: {exc}".splitlines()[0]))
            measured = []
        for fm in measured:
            rows.append({"file": name, "language": lang,
                         "function": fm.name, "line": fm.lineno, **fm.metrics})  # fmt: skip
    out = pd.DataFrame(rows)
    out.attrs["skipped"] = skipped  # [(file, reason)] for files that could not be parsed
    return out


# radon's raw line counter re-tokenises a multi-line statement once per added line, so a
# statement spanning thousands of lines (a data table such as matplotlib's colour maps) costs
# minutes. Files with such a statement get no Maintainability Index (the note says why).
LONG_STATEMENT_LINES = 300
MI_COLUMNS = ["file", "maintainability_index", "mi_rank", "sloc", "note"]


def file_maintainability(
    paths: list[str | Path], root: str | Path = ".", progress: Callable | None = None
) -> pd.DataFrame:
    """Maintainability Index per file (0-100, radon rank A = 20-100 is good)."""
    rows = []
    files = python_files(paths, root)
    for i, (f, name) in enumerate(files, 1):
        if progress:
            progress(i - 1, len(files), name)
        src = f.read_text(encoding="utf-8", errors="replace")
        try:
            rows.append(_file_mi(src, name, language_of(f)))
        except Exception:  # unparsable file: measure_tree reports it as skipped
            pass
    return pd.DataFrame(rows, columns=MI_COLUMNS)


def _longest_simple_statement(tree: ast.AST) -> int:
    """Line span of the longest non-compound statement (an expression, assignment, ...)."""
    spans = [
        n.end_lineno - n.lineno + 1
        for n in ast.walk(tree)
        if isinstance(n, ast.stmt) and not hasattr(n, "body")
    ]
    return max(spans, default=0)


def _file_mi(src: str, name: str, lang: str) -> dict:
    """Maintainability Index row for one file (same result as radon's mi_visit for Python)."""
    import math

    note = ""
    if lang == "Python":
        tree = ast.parse(src)
        span = _longest_simple_statement(tree)
        if span > LONG_STATEMENT_LINES:
            note = f"{span} satırlık tek ifade (veri tablosu): bakım puanı hesaplanmadı"
            return {"file": name, "maintainability_index": np.nan, "mi_rank": "-",
                    "sloc": np.nan, "note": note}  # fmt: skip
        raw = analyze(src)  # parsed and counted once (radon's mi_visit does the same steps)
        comments = (raw.comments + raw.multi) / raw.sloc * 100 if raw.sloc else 0
        volume = h_visit_ast(tree).total.volume
        cc = ComplexityVisitor.from_ast(tree).total_complexity
        mi = mi_compute(volume, cc, raw.lloc, comments)
        sloc = raw.sloc
    else:
        # Visual Studio / radon formula without the comment term, from function totals
        fns = MEASURERS[lang](src, name)
        volume = sum(fm.metrics["v"] for fm in fns)
        cc = sum(fm.metrics["v(g)"] for fm in fns)
        sloc = sum(fm.metrics["lOCode"] for fm in fns)
        raw_mi = 171 - 5.2 * math.log(max(volume, 1)) - 0.23 * cc - 16.2 * math.log(max(sloc, 1))
        mi = max(0.0, raw_mi * 100 / 171)
    if mi == 0.0:
        # the formula goes below zero for very large and branchy files; radon and Visual
        # Studio clamp it to 0, so 0 means "below the scale", not a measurement error
        note = (f"çok büyük/karmaşık dosya (toplam karmaşıklık {cc:.0f}, {sloc:.0f} kod satırı): "
                "formül 0'ın altına düşüyor, 0'a sabitlendi")  # fmt: skip
    return {"file": name, "maintainability_index": mi, "mi_rank": mi_rank(mi), "sloc": sloc,
            "note": note}  # fmt: skip


def risk_matrix(df: pd.DataFrame) -> np.ndarray:
    """log1p of the size and complexity metrics (Menzies et al. 2007 use log-filtered metrics)."""
    return np.log1p(df[list(RISK_FEATURES)].to_numpy(dtype=float))


def make_risk_model(seed: int = 42) -> Pipeline:
    """Standardised log metrics -> class-balanced logistic regression (simple, transferable)."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
    )


def nasa_training_data(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """All four PROMISE projects stacked, with the risk features and a 'defective' label."""
    parts = []
    for name in DATASETS:
        X, y = load_dataset(name, "promise", raw_dir)
        part = X[list(RISK_FEATURES)].fillna(X[list(RISK_FEATURES)].median()).copy()
        part["defective"] = y
        part["project"] = name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def cross_project_auc(nasa: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Leave-one-project-out AUC: train on three NASA projects, test on the fourth."""
    rows = []
    for test in nasa.project.unique():
        tr, te = nasa[nasa.project != test], nasa[nasa.project == test]
        model = make_risk_model(seed).fit(risk_matrix(tr), tr.defective)
        auc = roc_auc_score(te.defective, model.predict_proba(risk_matrix(te))[:, 1])
        rows.append({"test_project": test, "train_rows": len(tr), "test_rows": len(te),
                     "auc": auc})  # fmt: skip
    return pd.DataFrame(rows)


def score_functions(functions: pd.DataFrame, nasa: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Fit on all NASA modules and give every one of our functions a defect-risk score."""
    model = make_risk_model(seed).fit(risk_matrix(nasa), nasa.defective)
    out = functions.copy()
    out["risk"] = model.predict_proba(risk_matrix(functions))[:, 1]
    return out.sort_values("risk", ascending=False).reset_index(drop=True)


def plot_points(scored: pd.DataFrame, max_names: int = 8) -> pd.DataFrame:
    """One row per (loc, v(g)) position of the size-complexity chart.

    Functions of equal size and complexity (e.g. the C and Java port of the same function) fall
    on the same spot; they are merged so none is hidden: n = how many, risk = the highest one,
    functions = 'file: function (line)' list for the tooltip (at most ``max_names`` names).

    Türkçe özet: Aynı satır sayısı ve karmaşıklıktaki fonksiyonlar grafikte üst üste düşer;
    burada tek noktada toplanır ve kaç tane olduğu (n) ile adları saklanır.
    """

    def names(group: pd.DataFrame) -> str:
        triples = zip(group.file, group.function, group.line, strict=True)
        items = [f"{f}: {fn} ({ln})" for f, fn, ln in triples]
        extra = len(items) - max_names
        return " · ".join(items[:max_names]) + (f" · … +{extra}" if extra > 0 else "")

    rows = [
        {"loc": loc, "v(g)": vg, "n": len(g), "risk": g.risk.max(), "functions": names(g)}
        for (loc, vg), g in scored.sort_values("risk", ascending=False).groupby(
            ["loc", "v(g)"], sort=False
        )
    ]
    return pd.DataFrame(rows, columns=["loc", "v(g)", "n", "risk", "functions"])
