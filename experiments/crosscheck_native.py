"""Cross-checks with real compilers and an independent measurement tool.

Türkçe özet:
1. C ve Java örnek çözücüleri katı uyarı ayarlarıyla derlenir, gerçek QUBO problemlerinde Python
   çözücüsüyle aynı çözümü ve enerjiyi bulup bulmadıkları kontrol edilir.
2. Dışarıdan alınmış bir C kütüphanesi (cJSON) derlenip küçük bir programla çalıştırılır.
3. C fonksiyonlarının McCabe karmaşıklığı GCC'nin kendi kontrol akış grafiğinden (M = E - N + 2)
   hesaplanır ve bizim ölçümümüzle karşılaştırılır (bizim örnek + cJSON).
4. Java metotlarının McCabe karmaşıklığı bağımsız bir araçla (PMD) hesaplanır ve bizim ölçümümüzle
   karşılaştırılır (bizim örnek + Apache Commons Lang).

Usage: python experiments/crosscheck_native.py   (results in results/crosscheck/)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qfs_sdp import native  # noqa: E402
from qfs_sdp.code_metrics import measure_c_source  # noqa: E402
from qfs_sdp.data import load_dataset  # noqa: E402
from qfs_sdp.native_check import compare_java as compare_java_with_pmd  # noqa: E402
from qfs_sdp.qubo import importance_vector, qubo_matrix, redundancy_matrix  # noqa: E402
from qfs_sdp.solvers import brute_force, find_alpha_for_k, simulated_annealing  # noqa: E402

OUT = ROOT / "results" / "crosscheck"
CJSON = native.EXTERNAL / "cjson"
LANG3_JAR = native.EXTERNAL / "commons-lang3" / "commons-lang3-3.17.0-sources.jar"
LANG3_SRC = native.EXTERNAL / "commons-lang3" / "src"


def qubo_instances(seed: int = 42) -> list[tuple[str, np.ndarray]]:
    """Real QFS problems (4 PROMISE datasets, 21 metrics, k = 4 and 8) plus random ones."""
    out = []
    for ds in ["CM1", "JM1", "KC1", "PC1"]:
        X, y = load_dataset(ds, "promise", ROOT / "data" / "raw")
        X = X.fillna(X.mean()).to_numpy()
        imp, R = importance_vector(X, y), redundancy_matrix(X)
        for k in (4, 8):
            alpha = find_alpha_for_k(imp, R, k, method="simulated_annealing", seed=seed).alpha
            out.append((f"{ds} k={k}", qubo_matrix(imp, R, alpha)))
    rng = np.random.default_rng(seed)
    for i in range(3):
        A = rng.normal(size=(16, 16))
        out.append((f"random-16 #{i + 1}", (A + A.T) / 2))
    return out


def check_solvers(work: Path) -> pd.DataFrame:
    exe = native.compile_c(native.C_EXAMPLE, work)
    classes = native.compile_java(native.JAVA_EXAMPLE, work)
    rows = []
    for name, Q in qubo_instances():
        n = len(Q)
        qfile = native.write_qubo(Q, work / "q.txt")
        bf = brute_force(Q)
        row = {"problem": name, "n": n, "python_bf_energy": bf.energy, "k_opt": int(bf.x.sum())}
        for label, fn, target in [("c", native.run_c, exe), ("java", native.run_java, classes)]:
            for method in ("bf", "sa"):
                t = time.perf_counter()
                r = fn(target, qfile, n, method)
                row[f"{label}_{method}_s"] = round(time.perf_counter() - t, 2)
                row[f"{label}_{method}_same_x"] = bool((r.x == bf.x).all())
                row[f"{label}_{method}_energy_diff"] = abs(r.energy - bf.energy)
        sa = simulated_annealing(Q, num_reads=100, seed=42)
        row["python_sa_same_x"] = bool((sa.x == bf.x).all())
        rows.append(row)
    return pd.DataFrame(rows)


def check_cjson(work: Path) -> dict:
    driver = ROOT / "tests" / "native" / "cjson_check.c"
    exe = native.compile_c(driver, work, ["-I", str(CJSON), str(CJSON / "cJSON.c")])
    res = native._run([str(exe)])
    lines = res.stdout.strip().splitlines()
    ok = res.returncode == 0 and lines[-1:] == ["OK"]
    parsed = json.loads(lines[0]) if ok else None
    built = json.loads(lines[1]) if ok else None
    return {
        "compiled_with": " ".join(native.C_FLAGS),
        "program_ok": ok,
        "roundtrip_k": parsed["k"] if parsed else None,
        "built_selected": len(built["selected"]) if built else None,
        "output": res.stdout.strip(),
    }


def compare_c(work: Path) -> pd.DataFrame:
    rows = []
    for src, extra in [(native.C_EXAMPLE, []), (CJSON / "cJSON.c", ["-I", str(CJSON)])]:
        g = native.gcc_cfg_complexity(src, work / src.stem, extra)
        ours = pd.DataFrame(
            [{"function": f.name, "line": f.lineno, "our_cc": f.metrics["v(g)"]}
             for f in measure_c_source(src.read_text(encoding="utf-8"), src.name)]
        )  # fmt: skip
        m = ours.merge(g, on="function", how="outer", indicator=True)
        m.insert(0, "file", src.name)
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def extract_lang3() -> list[Path]:
    if not LANG3_SRC.exists():
        with zipfile.ZipFile(LANG3_JAR) as z:
            for info in z.infolist():
                if info.filename.endswith(".java") and ".." not in info.filename:
                    z.extract(info, LANG3_SRC)
    return sorted(LANG3_SRC.rglob("*.java"))


def compare_java(work: Path) -> tuple[pd.DataFrame, list]:
    """Our McCabe vs PMD on the Java example and Commons Lang (see native_check.compare_java)."""
    return compare_java_with_pmd([native.JAVA_EXAMPLE, *extract_lang3()], work)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    native.fetch_external()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        solvers = check_solvers(work)
        solvers.to_csv(OUT / "native_solvers.csv", index=False)
        print(solvers.to_string(index=False))
        cj = check_cjson(work)
        (OUT / "cjson_check.json").write_text(json.dumps(cj, indent=2, ensure_ascii=False),
                                              encoding="utf-8")  # fmt: skip
        print(json.dumps(cj, indent=2, ensure_ascii=False))
        c = compare_c(work)
        c.to_csv(OUT / "c_mccabe_vs_gcc.csv", index=False)
        j, errors = compare_java(work)
        j.to_csv(OUT / "java_mccabe_vs_pmd.csv", index=False)

    both = c[c._merge == "both"]
    jm = j.dropna(subset=["our_cc"])
    rows = []
    for label, part in [("örnek (qubo_solver.c)", both[both.file == "qubo_solver.c"]),
                        ("dış kod (cJSON.c)", both[both.file == "cJSON.c"])]:  # fmt: skip
        rows.append({"dil": "C", "kod": label, "karşılaştırılan": len(part),
                     "aynı": int((part.our_cc == part.gcc_cc).sum()),
                     "bağımsız ölçüm": "GCC kontrol akış grafiği (M = E − N + 2)"})  # fmt: skip
    own = jm.file == "QuboSolver.java"
    for label, part in [("örnek (QuboSolver.java)", jm[own]),
                        ("dış kod (Commons Lang 3.17)", jm[~own])]:  # fmt: skip
        rows.append({"dil": "Java", "kod": label, "karşılaştırılan": len(part),
                     "aynı": int((part.our_cc == part.pmd_cc).sum()),
                     "PMD kurallarıyla aynı": int((part.our_cc_pmd_rules == part.pmd_cc).sum()),
                     "bağımsız ölçüm": "PMD 7.30 CyclomaticComplexity"})  # fmt: skip
    summary = pd.DataFrame(rows)
    summary["oran (%)"] = (100 * summary["aynı"] / summary["karşılaştırılan"]).round(1)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(both[both.our_cc != both.gcc_cc][["file", "function", "line", "our_cc", "gcc_cc"]]
          .to_string(index=False))  # fmt: skip
    print(f"PMD processing errors: {len(errors)}; methods without a body: {j.our_cc.isna().sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
