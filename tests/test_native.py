"""Real-compiler and independent-tool checks of the C/Java examples and of our measurements.

Skipped automatically on a machine without gcc / javac / PMD (the main pipeline does not need them).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from qfs_sdp import native
from qfs_sdp.code_metrics import measure_c_source, measure_java_source
from qfs_sdp.solvers import brute_force

needs_gcc = pytest.mark.skipif(native.find_gcc() is None, reason="gcc not installed")
needs_jdk = pytest.mark.skipif(native.find_jdk() is None, reason="JDK (javac) not installed")
needs_pmd = pytest.mark.skipif(native.find_pmd() is None, reason="PMD not installed")
HAVE_CJSON = (native.EXTERNAL / "cjson" / "cJSON.c").exists()


def _problems():
    rng = np.random.default_rng(7)
    out = []
    for n in (6, 12):
        A = rng.normal(size=(n, n))
        out.append((A + A.T) / 2)
    # a QFS-shaped problem: negative diagonal (importance), positive off-diagonal (redundancy)
    Q = np.abs(rng.normal(scale=0.05, size=(10, 10)))
    Q = (Q + Q.T) / 2
    np.fill_diagonal(Q, -rng.uniform(0.05, 0.2, size=10))
    out.append(Q)
    return out


@needs_gcc
@needs_jdk
def test_c_and_java_examples_compile_strictly_and_match_python(tmp_path):
    exe = native.compile_c(native.C_EXAMPLE, tmp_path)  # -Wall -Wextra -Wpedantic -Werror
    classes = native.compile_java(native.JAVA_EXAMPLE, tmp_path)  # -Xlint:all -Werror
    for Q in _problems():
        qfile = native.write_qubo(Q, tmp_path / "q.txt")
        best = brute_force(Q)
        for res in (native.run_c(exe, qfile, len(Q), "bf"),
                    native.run_java(classes, qfile, len(Q), "bf")):  # fmt: skip
            assert (res.x == best.x).all()
            assert res.energy == pytest.approx(best.energy, abs=1e-6)  # printed with 6 decimals


@needs_jdk
def test_java_example_prints_a_decimal_point_under_turkish_locale(tmp_path):
    # regression: printf without Locale.ROOT printed "-1,500000" on a Turkish system
    classes = native.compile_java(native.JAVA_EXAMPLE, tmp_path)
    qfile = native.write_qubo(np.array([[-1.0, 2.0], [2.0, -0.5]]), tmp_path / "q.txt")
    env = dict(os.environ, JAVA_TOOL_OPTIONS="-Duser.language=tr -Duser.country=TR")
    java = native.find_jdk() / ("java.exe" if os.name == "nt" else "java")
    res = native._run([str(java), "-cp", str(classes), "QuboSolver", str(qfile), "bf"], env=env)
    assert "energy: -1.000000" in res.stdout


@needs_gcc
@pytest.mark.skipif(not HAVE_CJSON, reason="data/external/cjson missing (fetch_external)")
def test_external_cjson_compiles_and_runs(tmp_path):
    cj = native.EXTERNAL / "cjson"
    driver = Path(__file__).parent / "native" / "cjson_check.c"
    exe = native.compile_c(driver, tmp_path, ["-I", str(cj), str(cj / "cJSON.c")])
    res = native._run([str(exe)])
    lines = res.stdout.strip().splitlines()
    assert res.returncode == 0 and lines[-1] == "OK", res.stdout
    parsed, built = json.loads(lines[0]), json.loads(lines[1])
    assert parsed["k"] == 4 and parsed["optimal"] is True and parsed["note"] is None
    assert built["selected"] == parsed["metrics"]


C_BRANCHY = """int g(void) { return 1; }
int f(int a, int b) {
    int s = 0;
    for (int i = 0; i < a; i++) {
        if (i % 2 == 0 && i > b) s += i;
        else if (i == 3 || b < 0) s--;
    }
    while (s > 100) s /= 2;
    switch (a) { case 1: s++; break; case 2: s += 2; break; default: break; }
    return s > 0 ? g() : -g();  /* GCC folds s > 0 ? s : -s into abs(); calls stop that */
}
"""


@needs_gcc
def test_our_c_mccabe_equals_gccs_control_flow_graph(tmp_path):
    src = tmp_path / "branchy.c"
    src.write_text(C_BRANCHY, encoding="utf-8")
    for path in (src, native.C_EXAMPLE):
        gcc = native.gcc_cfg_complexity(path, tmp_path / path.stem).set_index("function").gcc_cc
        ours = {f.name: f.metrics["v(g)"]
                for f in measure_c_source(path.read_text(encoding="utf-8"), path.name)}  # fmt: skip
        assert ours == gcc.to_dict()
    assert gcc.min() >= 1


def test_tool_output_decodes_utf8_and_the_windows_code_page():
    import locale

    assert native.decode_tool_output("Masaüstü".encode()) == "Masaüstü"
    local = locale.getpreferredencoding(False)
    assert native.decode_tool_output("Masaüstü".encode(local, errors="replace")).startswith("Masa")


@needs_pmd
def test_pmd_works_in_a_folder_with_turkish_characters(tmp_path):
    # regression: on a Desktop such as ...\OneDrive\Masaüstü PMD's report is not UTF-8
    folder = tmp_path / "Masaüstü çalışma"
    folder.mkdir()
    java = folder / native.JAVA_EXAMPLE.name
    java.write_bytes(native.JAVA_EXAMPLE.read_bytes())
    work = tmp_path / "work"
    work.mkdir()
    pmd, errors = native.pmd_cyclomatic([java], work)
    assert not errors and len(pmd) == 8
    assert Path(pmd.path.iloc[0]) == java.resolve()


@needs_pmd
def test_our_java_mccabe_equals_pmd_on_the_example_up_to_pmds_throw_rule(tmp_path):
    pmd, errors = native.pmd_cyclomatic([native.JAVA_EXAMPLE], tmp_path)
    assert not errors and len(pmd) == 8
    pmd["name"] = "QuboSolver." + pmd.method.str.replace(r"\(.*$", "", regex=True)
    ours = {f.name: f for f in measure_java_source(native.JAVA_EXAMPLE.read_text(encoding="utf-8"),
                                                   native.JAVA_EXAMPLE.name)}  # fmt: skip
    lines = native.JAVA_EXAMPLE.read_text(encoding="utf-8").splitlines()
    for row in pmd.itertuples():
        f = ours[row.name]
        body = "\n".join(lines[f.lineno - 1 : f.lineno - 1 + f.metrics["loc"]])
        # PMD adds 1 per `throw`; McCabe/NASA (and lizard) do not
        assert f.metrics["v(g)"] + body.count("throw ") == row.pmd_cc, row.name
