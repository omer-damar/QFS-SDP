"""Compile the user's C/C++ and Java code and compare our McCabe numbers with GCC and PMD.

Used by the app's "compiler check" section and by experiments/crosscheck_native.py.

Türkçe özet: Uygulamada seçilen kod için üç kontrol yapılır (program çalıştırılmaz):
1. Derleme: C dosyaları gcc, C++ dosyaları g++, Java dosyaları javac ile uyarılar açık derlenir.
   Her dosya için hata ve uyarı sayısı ile derleyicinin mesajları gösterilir.
2. C: her fonksiyonun McCabe değeri GCC'nin derlerken kurduğu kontrol akış grafiğinden
   (M = E − N + 2) hesaplanır ve bizim ölçümümüzle karşılaştırılır.
3. Java: her metodun McCabe değeri bağımsız bir araçla (PMD) hesaplanır ve karşılaştırılır. PMD'nin
   tanımı iki noktada farklıdır (her `throw` +1; koşul dışındaki && / || sayılmaz); bu fark ayrıca
   düzeltilerek de karşılaştırılır.
Fark çıkan her fonksiyon için kaynak koddan "olası neden" yazılır.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from qfs_sdp import native
from qfs_sdp.code_metrics import language_of, measure_c_source, measure_java_source, python_files

C_SOURCE_EXT = {".c"}
CPP_SOURCE_EXT = {".cpp", ".cc", ".cxx"}
HEADER_EXT = {".h", ".hpp", ".hh", ".hxx"}
WARN_FLAGS = ["-Wall", "-Wextra", "-fdiagnostics-color=never"]
COMPILE_TIMEOUT = 300  # seconds per compiler run

Progress = Callable[[int, int, str], None] | None

_GCC_DIAG = re.compile(r": (warning|error|fatal error): ", re.M)
_JAVAC_DIAG = re.compile(r"^(.+\.java):\d+: (warning|error): ", re.M | re.I)
_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
_BRANCH_LINE = re.compile(r"\b(if|while|for|case)\b|\?")


# --------------------------------------------------------------------------------------- tools
def tool_status() -> dict[str, Path | None]:
    """Where each external tool is (None when it is not installed)."""
    return {
        "gcc": native.find_gcc(),
        "g++": native.find_gpp(),
        "javac": native.find_jdk(),
        "pmd": native.find_pmd(),
    }


def tool_versions(status: dict[str, Path | None]) -> dict[str, str]:
    """Short version text per tool, e.g. {'gcc': 'GCC 16.2.0', 'javac': 'javac 17.0.21'}."""
    out = {}
    if status.get("gcc"):
        res = native._run([str(status["gcc"]), "-dumpfullversion"], timeout=30)
        out["gcc"] = f"GCC {res.stdout.strip()}"
    if status.get("javac"):
        javac = status["javac"] / native._exe("javac")
        res = native._run([str(javac), "-version"], timeout=60)
        out["javac"] = (res.stdout or res.stderr).strip()
    if status.get("pmd"):
        out["pmd"] = status["pmd"].parents[1].name.replace("pmd-bin-", "PMD ")
    return out


# ------------------------------------------------------------------------------------- compile
def native_files(paths: list[str | Path], root: str | Path) -> list[tuple[Path, str]]:
    """(file, display name) for the C/C++ and Java files in the given files or folders."""
    return [(f, n) for f, n in python_files(paths, root) if language_of(f) in ("C/C++", "Java")]


def _include_args(files: list[Path]) -> list[str]:
    """-I for every folder that holds a header, so '#include "x.h"' resolves across folders."""
    dirs = sorted({f.parent for f in files if f.suffix.lower() in HEADER_EXT})
    return [a for d in dirs for a in ("-I", str(d))]


def compile_sources(
    files: list[tuple[Path, str]], work: Path, progress: Progress = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Compile every C/C++ source with gcc/g++ (-c, warnings on) and all Java files with javac.

    Returns one row per compiled file (file, language, compiler, errors, warnings, ok) and the
    compiler messages per file. Headers are not compiled on their own; they are compiled through
    the sources that include them. Nothing is linked or run.
    """
    work.mkdir(parents=True, exist_ok=True)
    paths = [f for f, _ in files]
    inc = _include_args(paths)
    rows, messages = [], {}
    c_like = [(f, n) for f, n in files if f.suffix.lower() in C_SOURCE_EXT | CPP_SOURCE_EXT]
    java = [(f, n) for f, n in files if f.suffix.lower() == ".java"]
    total = len(c_like) + (1 if java else 0)
    for i, (f, name) in enumerate(c_like):
        if progress:
            progress(i, total, name)
        cpp = f.suffix.lower() in CPP_SOURCE_EXT
        compiler = native.find_gpp() if cpp else native.find_gcc()
        row = {"file": name, "language": "C++" if cpp else "C", "compiler": "g++" if cpp else "gcc"}
        if compiler is None:
            rows.append({**row, "errors": np.nan, "warnings": np.nan, "ok": None})
            continue
        out = work / f"obj{i}"
        out.mkdir(exist_ok=True)
        cmd = [str(compiler), *WARN_FLAGS, *inc, "-c", "-o", str(out / "x.o"), str(f)]
        res = native._run(cmd, cwd=out, timeout=COMPILE_TIMEOUT)
        kinds = _GCC_DIAG.findall(res.stderr)
        errors = sum(k != "warning" for k in kinds)
        rows.append({**row, "errors": errors, "warnings": kinds.count("warning"),
                     "ok": res.returncode == 0})  # fmt: skip
        if res.stderr.strip():
            messages[name] = shorten_paths(res.stderr.strip(), files)
    if java:
        if progress:
            progress(len(c_like), total, "javac")
        rows += _compile_java(java, work, messages)
    return pd.DataFrame(rows), messages


def _compile_java(java: list[tuple[Path, str]], work: Path, messages: dict) -> list[dict]:
    """All Java files in one javac run (they may use each other); counts split per file."""
    jdk = native.find_jdk()
    base = {"language": "Java", "compiler": "javac"}
    if jdk is None:
        return [{"file": n, **base, "errors": np.nan, "warnings": np.nan, "ok": None}
                for _, n in java]  # fmt: skip
    argfile = work / "javac_files.txt"  # long folders would overflow the Windows command line
    argfile.write_text("\n".join(f'"{f.resolve().as_posix()}"' for f, _ in java), encoding="utf-8")
    # file.encoding=UTF-8: javac reads the @file in the default charset, which on JDK 17 is the
    # Windows code page; a path like ...\Masaüstü\... would then not be found
    cmd = [str(jdk / native._exe("javac")), "-J-Duser.language=en", "-J-Dfile.encoding=UTF-8",
           "-J-Dsun.stderr.encoding=UTF-8", "-encoding", "UTF-8", "-Xlint:all", "-proc:none",
           "-d", str(work / "classes"), f"@{argfile}"]  # fmt: skip
    res = native._run(cmd, cwd=work, timeout=COMPILE_TIMEOUT)
    text = res.stderr + res.stdout
    per_file: dict[Path, list[str]] = {}
    for m in _JAVAC_DIAG.finditer(text):
        per_file.setdefault(Path(m.group(1)).resolve(), []).append(m.group(2).lower())
    # javac failed but no error names a file (e.g. a bad option): then nothing compiled
    unexplained = res.returncode != 0 and not any("error" in k for k in per_file.values())
    rows = []
    for f, name in java:
        kinds = per_file.get(f.resolve(), [])
        errors = kinds.count("error")
        rows.append({"file": name, **base, "errors": errors, "warnings": kinds.count("warning"),
                     "ok": errors == 0 and not unexplained})  # fmt: skip
    if text.strip():
        messages["javac (tüm Java dosyaları)"] = shorten_paths(text.strip(), java)
    return rows


# ------------------------------------------------------------------------- C: ours vs GCC's CFG
def shorten_paths(text: str, files: list[tuple[Path, str]]) -> str:
    """Replace each file's full path in compiler output by its short display name."""
    for f, name in sorted(files, key=lambda fn: -len(str(fn[0]))):
        for form in {str(f), str(f.resolve()), f.resolve().as_posix()}:
            text = text.replace(form, name)
    return text


def _strip_comments_and_strings(text: str) -> str:
    return _COMMENT_OR_STRING.sub('""', text)


_MACRO_DEF = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(([^)]*)\)(.*)$", re.M)
_DECISION = re.compile(r"&&|\|\||\?|\b(?:if|while|for|case)\b")


def function_macros(text: str) -> dict[str, int]:
    """Decisions (&&, ||, ?:, if, while, for, case) inside each function-like #define of a file.

    A macro that calls another macro of the same file inherits its decisions, so
    `#define cannot(b) (!can(b))` counts as many as `can`. GCC sees the expanded code, our count
    sees the macro's name only: every call of such a macro is a difference of that many.
    """
    joined = re.sub(r"\\\r?\n", " ", text)
    bodies = {
        m.group(1): _strip_comments_and_strings(m.group(3)) for m in _MACRO_DEF.finditer(joined)
    }
    own = {name: len(_DECISION.findall(body)) for name, body in bodies.items()}
    total = dict(own)
    for _ in range(len(bodies)):  # resolve macros calling macros (depth <= number of macros)
        total = {name: own[name] + sum(total[m] * len(re.findall(rf"\b{m}\s*\(", body))
                                       for m in bodies if m != name)
                 for name, body in bodies.items()}  # fmt: skip
    return total


def c_difference_hint(
    body: str, macros: dict[str, int] | None = None, gap: int | None = None
) -> str:
    """Likely reasons, read from the function's source, why GCC's graph differs from the text.

    `macros` (from `function_macros` of the same file) lets the hint name the macros the function
    calls and how many decisions they add once expanded; `gap` (GCC minus ours) says whether
    that explains the whole difference.
    """
    code = _strip_comments_and_strings(body)
    macros = macros or {}
    reasons = []
    if re.search(r"^\s*#\s*(if|ifdef|ifndef|elif)\b", code, re.M):
        reasons.append("#if/#ifdef: derleyici yalnızca seçilen dalı görür")
    used = {n: len(re.findall(rf"\b{n}\s*\(", code)) for n, d in macros.items() if d}
    used = {n: c for n, c in used.items() if c}
    if used:
        added = sum(c * macros[n] for n, c in used.items())
        names = ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in sorted(used.items()))
        reason = f"dosyadaki makrolar ({names}) açılınca {added} karar daha (&&, ||, ?:) çıkar"
        reasons.append(reason + ("; farkın tamamı bu" if gap == added else ""))
    inner = code[code.find("{") + 1 :]  # skip the signature (e.g. CJSON_PUBLIC(type) name(...))
    unknown = [n for n in re.findall(r"\b([A-Z][A-Z0-9_]{2,})\s*\(", inner) if n not in macros]
    if unknown:
        reasons.append("makro: açılınca &&, || ya da if içerebilir")
    if re.search(r"\bcase\b[^;{}]*:\s*\n\s*(case\b|default\s*:)", code):
        reasons.append("art arda case etiketleri: GCC aynı gövdeye gidenleri birleştirir")
    if "?" in code:
        reasons.append("?: ifadesi dalsız işleme çevrilmiş olabilir")
    return "; ".join(reasons) or "kaynakta belirgin neden yok"


def compare_c(
    files: list[tuple[Path, str]], work: Path, std: str | None = None, progress: Progress = None
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Our McCabe vs GCC's control-flow graph for every .c file that compiles.

    Returns one row per function (file, function, line, our_cc, gcc_cc, result, hint) and the
    files GCC could not compile [(file, first error line)].
    """
    paths = [f for f, _ in files]
    inc = _include_args(paths)
    c_files = [(f, n) for f, n in files if f.suffix.lower() in C_SOURCE_EXT]
    rows, failed = [], []
    for i, (f, name) in enumerate(c_files):
        if progress:
            progress(i, len(c_files), name)
        text = f.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        macros = function_macros(text)
        try:
            gcc = native.gcc_cfg_complexity(f, work / f"cfg{i}", inc, std=std)
        except RuntimeError as exc:
            first = next((ln for ln in str(exc).splitlines() if "error" in ln), str(exc))
            failed.append((name, shorten_paths(first.strip(), files)[:300]))
            continue
        ours = pd.DataFrame(
            [{"function": fm.name, "line": fm.lineno, "loc": fm.metrics["loc"],
              "our_cc": fm.metrics["v(g)"]} for fm in measure_c_source(text, f.name)],
            columns=["function", "line", "loc", "our_cc"],
        )  # fmt: skip
        m = ours.merge(gcc[["function", "gcc_cc"]], on="function", how="outer", indicator="side")
        for r in m.itertuples():
            if r.side == "left_only":
                result, hint = "yalnızca bizde", "GCC görmedi: #if/#ifdef ile dışarıda kalmış"
            elif r.side == "right_only":
                result, hint = "yalnızca GCC'de", "kaynakta yok: başlık dosyasından ya da makrodan"
            elif r.our_cc == r.gcc_cc:
                result, hint = "aynı", ""
            else:
                body = "\n".join(lines[int(r.line) - 1 : int(r.line) - 1 + int(r.loc)])
                gap = int(r.gcc_cc - r.our_cc)
                result, hint = "farklı", c_difference_hint(body, macros, gap)
            rows.append({"file": name, "function": r.function, "line": r.line,
                         "our_cc": r.our_cc, "gcc_cc": r.gcc_cc, "result": result,
                         "hint": hint})  # fmt: skip
    cols = ["file", "function", "line", "our_cc", "gcc_cc", "result", "hint"]
    return pd.DataFrame(rows, columns=cols), failed


# ------------------------------------------------------------------------------ Java: ours vs PMD
def pmd_rule_counts(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """`throw` statements and &&/|| outside branch conditions in lines start..end (heuristic).

    PMD's CyclomaticComplexity adds 1 per `throw` and ignores && / || that are not part of an
    if/while/for/case/?: condition (e.g. `return a && b`); the McCabe/NASA convention does the
    opposite. Line-based: a condition that spans several lines is not recognised.
    """
    body = _strip_comments_and_strings("\n".join(lines[start - 1 : end]))
    throws = len(re.findall(r"\bthrow\b", body))
    outside = 0
    for line in body.splitlines():
        if not _BRANCH_LINE.search(line):
            outside += len(re.findall(r"&&|\|\|", line))
    return throws, outside


def compare_java(
    files: list[Path], work: Path, names: dict[Path, str] | None = None
) -> tuple[pd.DataFrame, list]:
    """Our McCabe vs PMD's CyclomaticComplexity for every Java method.

    Rows: file, method, line, our_cc, pmd_cc, throws, bool_ops_outside_conditions,
    our_cc_pmd_rules (= our_cc + throws - bool_ops_outside_conditions). Interface and abstract
    methods (no body) are listed by PMD only and get our_cc = NaN. Also returns PMD's processing
    errors (files it could not parse).
    """
    names = names or {}
    work.mkdir(parents=True, exist_ok=True)
    pmd, errors = native.pmd_cyclomatic(files, work)
    ours, source = [], {}
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        source[str(f.resolve())] = text.splitlines()
        for fm in measure_java_source(text, f.name):
            ours.append({"path": str(f.resolve()), "function": fm.name, "line": fm.lineno,
                         "end": fm.lineno + fm.metrics["loc"] - 1,
                         "our_cc": fm.metrics["v(g)"]})  # fmt: skip
    ours = pd.DataFrame(ours, columns=["path", "function", "line", "end", "our_cc"])
    display = {str(f.resolve()): names.get(f, f.name) for f in files}
    rows = []
    if not pmd.empty:
        pmd["method_name"] = pmd.method.str.replace(r"\(.*$", "", regex=True)
    for p in pmd.itertuples():
        cand = ours[(ours.path == p.path) & (ours.line >= p.line) & (ours.line <= p.end_line)]
        cand = cand[cand.function.str.split(".").str[-1] == p.method_name]
        file = display.get(p.path, Path(p.path).name)
        if len(cand) >= 1:
            c = cand.iloc[0]
            throws, outside = pmd_rule_counts(source[p.path], int(c.line), int(c.end))
            rows.append({"file": file, "method": c.function, "line": int(c.line),
                         "our_cc": int(c.our_cc), "pmd_cc": p.pmd_cc, "throws": throws,
                         "bool_ops_outside_conditions": outside})  # fmt: skip
        else:  # interface/abstract methods: no body, so no function for lizard
            rows.append({"file": file, "method": p.method, "line": p.line,
                         "our_cc": np.nan, "pmd_cc": p.pmd_cc})  # fmt: skip
    cols = ["file", "method", "line", "our_cc", "pmd_cc", "throws", "bool_ops_outside_conditions"]
    out = pd.DataFrame(rows, columns=cols)
    out["our_cc_pmd_rules"] = out.our_cc + out.throws - out.bool_ops_outside_conditions
    return out, errors


def java_result(row) -> tuple[str, str]:
    """('aynı' | 'PMD tanımı' | 'farklı', reason) for one compare_java row."""
    if row.our_cc == row.pmd_cc:
        return "aynı", ""
    if row.our_cc_pmd_rules == row.pmd_cc:
        parts = []
        if row.throws:
            parts.append(f"{int(row.throws)} throw (PMD her birine +1 verir)")
        if row.bool_ops_outside_conditions:
            parts.append(f"koşul dışında {int(row.bool_ops_outside_conditions)} &&/|| "
                         "(PMD saymaz)")  # fmt: skip
        return "PMD tanımı", "; ".join(parts)
    return "farklı", "çok satırlı koşul ya da yardımcı sayımın kaçırdığı bir yapı"


# -------------------------------------------------------------------------------- all together
def check_sources(
    paths: list[str | Path],
    root: str | Path,
    work: Path,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Everything the app shows: tools, compile results, C vs GCC, Java vs PMD.

    progress(fraction, text) is called while it runs (for a progress bar).
    """
    work.mkdir(parents=True, exist_ok=True)
    files = native_files(paths, root)
    status = tool_status()
    out = {"tools": status, "versions": tool_versions(status), "n_files": len(files)}

    def stage(label: str, start: float, width: float) -> Progress:
        if progress is None:
            return None
        return lambda d, t, n: progress(start + width * d / max(t, 1), f"{label} ({d}/{t}): {n}")

    out["compile"], out["messages"] = compile_sources(files, work / "compile",
                                                      stage("Derleniyor", 0.0, 0.4))  # fmt: skip
    has_c = any(f.suffix.lower() in C_SOURCE_EXT for f, _ in files)
    out["c"], out["c_failed"] = (
        compare_c(files, work / "gcc", progress=stage("GCC grafiği", 0.4, 0.4))
        if has_c and status["gcc"] else (None, [])
    )  # fmt: skip
    java = [f for f, _ in files if f.suffix.lower() == ".java"]
    out["java"], out["pmd_errors"] = None, []
    if java and status["pmd"]:
        if progress:
            progress(0.8, f"PMD çalışıyor ({len(java)} Java dosyası)")
        j, errors = compare_java(java, work / "pmd", dict(files))
        j = j.dropna(subset=["our_cc"]).astype({"our_cc": int})
        res = [java_result(r) for r in j.itertuples()]
        j["result"] = [r[0] for r in res]
        j["hint"] = [r[1] for r in res]
        out["java"] = j
        out["pmd_errors"] = [
            (shorten_paths(e.get("filename", ""), files),
             shorten_paths(e.get("message", "").splitlines()[0], files))
            for e in errors
        ]  # fmt: skip
    return out
