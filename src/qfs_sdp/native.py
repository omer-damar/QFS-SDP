"""Compile and run the C and Java example solvers, and run PMD, for cross-checks.

Türkçe özet: `examples/` altındaki C ve Java çözücüleri gerçekten derlenip çalıştırılır ve aynı QUBO
problemlerinde Python çözücüsüyle karşılaştırılır. Java ölçümlerimiz bağımsız bir araçla (PMD) da
karşılaştırılır. Derleyici bulunamazsa ilgili testler atlanır; ana deney hattı bunlara bağlı
değildir.

Tools are looked up on PATH first, then in the per-user install folder used on the project machine
(`%LOCALAPPDATA%/Programs`: w64devkit, Temurin JDK, PMD).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C_EXAMPLE = ROOT / "examples" / "c" / "qubo_solver.c"
JAVA_EXAMPLE = ROOT / "examples" / "java" / "QuboSolver.java"
EXTERNAL = ROOT / "data" / "external"

# independent third-party code for the cross-checks (not committed; see data/external/KAYNAK.md)
EXTERNAL_FILES = {
    "cjson/cJSON.c": (
        "https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.19/cJSON.c",
        "298581a04a36c0165da4b0aade235c23088cb2faa58651d720ea2f3706ed0b0d",
    ),
    "cjson/cJSON.h": (
        "https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.19/cJSON.h",
        "25b0145150d500498e4d209cec69c18c42cf818bffcc54690be3b895a2a16dee",
    ),
    "cjson/LICENSE": (
        "https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.19/LICENSE",
        "a36dda207c36db5818729c54e7ad4e8b0c6fba847491ba64f372c1a2037b6d5c",
    ),
    "commons-lang3/commons-lang3-3.17.0-sources.jar": (
        "https://repo1.maven.org/maven2/org/apache/commons/commons-lang3/3.17.0/"
        "commons-lang3-3.17.0-sources.jar",
        "5fdcac21ad329766054a95367d7583dfcdca737d221d5e01a5f2a198c04c6b18",
    ),
}


def fetch_external(dest: Path = EXTERNAL) -> list[Path]:
    """Download the third-party sources if missing and verify their SHA-256."""
    import hashlib
    import urllib.request

    out = []
    for rel, (url, sha) in EXTERNAL_FILES.items():
        path = dest / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URLs)
                path.write_bytes(r.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            path.unlink()
            raise ValueError(f"SHA-256 mismatch for {rel}: {digest}")
        out.append(path)
    return out


C_FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
JAVAC_FLAGS = ["-Xlint:all", "-Werror"]


def _user_programs() -> Path | None:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "Programs" if base else None


def _exe(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def find_gcc() -> Path | None:
    """GCC on PATH, else the per-user w64devkit install."""
    hit = shutil.which("gcc")
    if hit:
        return Path(hit)
    prog = _user_programs()
    cand = prog / "w64devkit" / "bin" / _exe("gcc") if prog else None
    return cand if cand and cand.exists() else None


def find_gpp() -> Path | None:
    """g++ (C++ compiler) on PATH, else next to gcc."""
    hit = shutil.which("g++")
    if hit:
        return Path(hit)
    gcc = find_gcc()
    cand = gcc.parent / _exe("g++") if gcc else None
    return cand if cand and cand.exists() else None


def find_jdk() -> Path | None:
    """Folder holding javac and the matching java (JAVA_HOME, PATH, then per-user Temurin)."""
    homes = []
    if os.environ.get("JAVA_HOME"):
        homes.append(Path(os.environ["JAVA_HOME"]) / "bin")
    if shutil.which("javac"):
        homes.append(Path(shutil.which("javac")).parent)
    prog = _user_programs()
    if prog and prog.exists():
        homes += sorted((p / "bin" for p in prog.glob("jdk-*")), reverse=True)
    for b in homes:
        if (b / _exe("javac")).exists() and (b / _exe("java")).exists():
            return b
    return None


def find_pmd() -> Path | None:
    """PMD launcher (pmd.bat on Windows) on PATH, else the per-user install."""
    hit = shutil.which("pmd")
    if hit:
        return Path(hit)
    prog = _user_programs()
    if prog and prog.exists():
        for d in sorted(prog.glob("pmd-bin-*"), reverse=True):
            launcher = d / "bin" / ("pmd.bat" if os.name == "nt" else "pmd")
            if launcher.exists():
                return launcher
    return None


def decode_tool_output(raw: bytes) -> str:
    """UTF-8 if valid, else the Windows code page.

    PMD writes non-ASCII paths (e.g. ...\\Masaüstü\\...) in the code page, not in UTF-8.
    """
    import locale

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False), errors="replace")


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False, **kw)  # fmt: skip


def compile_c(src: Path, out_dir: Path, extra: list[str] | None = None) -> Path:
    """Compile one C file with warnings as errors; returns the executable."""
    gcc = find_gcc()
    if gcc is None:
        raise FileNotFoundError("gcc not found")
    exe = out_dir / _exe(src.stem)
    res = _run([str(gcc), *C_FLAGS, *(extra or []), "-o", str(exe), str(src), "-lm"])
    if res.returncode != 0:
        raise RuntimeError(f"gcc failed:\n{res.stderr}")
    return exe


def compile_java(src: Path, out_dir: Path) -> Path:
    """Compile one Java file with all lint warnings as errors; returns the class folder."""
    jdk = find_jdk()
    if jdk is None:
        raise FileNotFoundError("javac not found")
    res = _run([str(jdk / _exe("javac")), *JAVAC_FLAGS, "-d", str(out_dir), str(src)])
    if res.returncode != 0:
        raise RuntimeError(f"javac failed:\n{res.stderr}")
    return out_dir


def write_qubo(Q: np.ndarray, path: Path) -> Path:
    """Write Q in the examples' text format: n, then n rows (full double precision)."""
    rows = [" ".join(f"{v:.17g}" for v in r) for r in np.asarray(Q, dtype=float)]
    path.write_text(f"{len(Q)}\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


@dataclass
class NativeResult:
    x: np.ndarray
    energy: float


_SEL = re.compile(r"selected:(.*)")
_EN = re.compile(r"features:\s*(\d+)\s+energy:\s*(\S+)")


def parse_output(text: str, n: int) -> NativeResult:
    sel = _SEL.search(text)
    en = _EN.search(text)
    if not sel or not en:
        raise ValueError(f"unexpected solver output: {text!r}")
    x = np.zeros(n, dtype=int)
    for tok in sel.group(1).split():
        x[int(tok)] = 1
    if int(en.group(1)) != x.sum():
        raise ValueError(f"feature count mismatch in {text!r}")
    return NativeResult(x, float(en.group(2)))


def run_c(exe: Path, qfile: Path, n: int, method: str, sweeps: int = 1000, seed: int = 42):
    res = _run([str(exe), str(qfile), method, str(sweeps), str(seed)])
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return parse_output(res.stdout, n)


def run_java(classes: Path, qfile: Path, n: int, method: str, sweeps: int = 1000, seed: int = 42):
    java = find_jdk() / _exe("java")
    cmd = [str(java), "-cp", str(classes), "QuboSolver", str(qfile), method, str(sweeps), str(seed)]
    res = _run(cmd)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return parse_output(res.stdout, n)


_FUNC = re.compile(r"^;; Function \S+ \((\S+), funcdef_no=\d+", re.M)


def _cfg_counts(dump: str) -> dict[str, tuple[int, int]]:
    """(nodes, edges) per function from GCC's text CFG dump made with -fdump-tree-cfg-blocks.

    Each block is listed as ";;   basic block N" followed by its successors (";;    succ: 3",
    continued on ";;                5" lines). Nodes = blocks + ENTRY + EXIT; edges = all successor
    entries + the single ENTRY edge.
    """
    out: dict[str, tuple[int, int]] = {}
    for part in re.split(r"(?=^;; Function )", dump, flags=re.M):
        m = _FUNC.match(part)
        if not m:
            continue
        blocks = edges = 0
        in_succ = False
        for line in part.splitlines():
            if line.startswith(";;   basic block "):
                blocks += 1
                in_succ = False
            elif line.startswith(";;    succ:"):
                edges += len(line.split(":", 1)[1].split())
                in_succ = True
            elif in_succ and line.startswith(";;") and line[2:].strip():
                edges += len(line[2:].split())
            else:
                in_succ = False
        out[m.group(1)] = (blocks + 2, edges + 1)
    return out


def gcc_cfg_complexity(
    src: Path, work: Path, extra: list[str] | None = None, std: str | None = "c99"
):
    """McCabe complexity of every C function from GCC's own control-flow graph.

    GCC builds the graph while compiling (-fdump-tree-cfg-blocks, before any optimisation); McCabe's
    definition is M = E - N + 2 (edges, nodes incl. entry and exit). `&&`/`||` and `?:` become
    separate branches in that graph, so this is the convention lizard uses too. Independent of our
    token-based measurement. Returns one row per function (function, gcc_cc, nodes, edges).
    std=None uses GCC's default C standard (for arbitrary user code).
    """
    import pandas as pd

    gcc = find_gcc()
    if gcc is None:
        raise FileNotFoundError("gcc not found")
    work.mkdir(parents=True, exist_ok=True)
    obj = work / (src.stem + ".o")
    std_flag = [f"-std={std}"] if std else []
    cmd = [str(gcc), *std_flag, "-O0", "-c", "-fdump-tree-cfg-blocks", *(extra or []),
           "-o", str(obj), str(src)]  # fmt: skip
    res = _run(cmd, cwd=work, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"gcc failed:\n{res.stderr}")
    dumps = sorted(work.glob(f"{src.name}.*t.cfg")) or sorted(work.glob("*.cfg"))
    if not dumps:
        raise RuntimeError("GCC wrote no CFG dump")
    counts = _cfg_counts(dumps[-1].read_text(encoding="utf-8", errors="replace"))
    rows = [{"function": f, "gcc_cc": e - n + 2, "nodes": n, "edges": e}
            for f, (n, e) in counts.items()]  # fmt: skip
    return pd.DataFrame(rows)


PMD_RULESET = """<?xml version="1.0"?>
<ruleset name="cyclo" xmlns="http://pmd.sourceforge.net/ruleset/2.0.0"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xsi:schemaLocation="http://pmd.sourceforge.net/ruleset/2.0.0
    https://pmd.sourceforge.io/ruleset_2_0_0.xsd">
  <description>Cyclomatic complexity of every method (report level 1)</description>
  <rule ref="category/java/design.xml/CyclomaticComplexity">
    <properties>
      <property name="methodReportLevel" value="1"/>
      <property name="classReportLevel" value="10000"/>
    </properties>
  </rule>
</ruleset>
"""

_PMD_MSG = re.compile(r"The (method|constructor) '([^']+)' has a cyclomatic complexity of (\d+)")


def pmd_cyclomatic(paths: list[Path], work: Path):
    """Run PMD's CyclomaticComplexity on Java files; one row per method (file, line, name, cc)."""
    import json

    import pandas as pd

    pmd = find_pmd()
    if pmd is None:
        raise FileNotFoundError("pmd not found")
    jdk = find_jdk()
    env = dict(os.environ)
    if jdk is not None:
        env["JAVA_HOME"] = str(jdk.parent)
        env["PATH"] = str(jdk) + os.pathsep + env.get("PATH", "")
    ruleset = work / "cyclo.xml"
    ruleset.write_text(PMD_RULESET, encoding="utf-8")
    listing = work / "files.txt"
    listing.write_text("\n".join(str(p) for p in paths), encoding="utf-8")
    report = work / "pmd.json"
    cmd = [str(pmd), "check", "--no-cache", "--no-progress", "-R", str(ruleset), "--file-list",
           str(listing), "-f", "json", "-r", str(report)]  # fmt: skip
    res = _run(cmd, env=env, shell=os.name == "nt")
    if not report.exists():
        raise RuntimeError(f"PMD failed:\n{res.stdout}\n{res.stderr}")
    data = json.loads(decode_tool_output(report.read_bytes()))
    rows = []
    for f in data.get("files", []):
        for v in f.get("violations", []):
            m = _PMD_MSG.search(v["description"])
            if m:
                rows.append({"path": str(Path(f["filename"]).resolve()), "line": v["beginline"],
                             "end_line": v["endline"], "method": m.group(2),
                             "pmd_cc": int(m.group(3))})  # fmt: skip
    return pd.DataFrame(rows), data.get("processingErrors", [])
