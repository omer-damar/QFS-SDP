"""Tests for measuring our own code with NASA-style metrics."""

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qfs_sdp.code_metrics import (
    RISK_FEATURES,
    cross_project_auc,
    measure_c_source,
    measure_java_source,
    measure_source,
    measure_tree,
    nasa_training_data,
    plot_points,
    score_functions,
)
from qfs_sdp.data import SOURCES

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HAVE_PROMISE = all((RAW / f.relpath).exists() for f in SOURCES["promise"].values())

SRC = textwrap.dedent(
    '''
    def simple(a):
        return a + 1


    class Box:
        def busy(self, x):
            """Doc line."""
            # a comment line
            total = 0

            for i in range(x):  # loop
                if i % 2 == 0 and i > 3:
                    total += i
                elif i == 1:
                    total -= 1
            return total
    '''
)


def test_function_level_metrics():
    rows = {fm.name: fm.metrics for fm in measure_source(SRC)}
    assert set(rows) == {"simple", "Box.busy"}
    s, b = rows["simple"], rows["Box.busy"]
    assert s["v(g)"] == 1 and s["loc"] == 2 and s["lOCode"] == 2
    # for + if + and + elif -> 1 + 4 decision points
    assert b["v(g)"] == 5
    assert b["loc"] == 11
    assert b["lOBlank"] == 1
    assert b["lOComment"] == 2  # docstring line + comment-only line
    assert b["locCodeAndComment"] == 1  # "for ...:  # loop"
    assert b["cc_rank"] == "A"
    assert all(k in b for k in RISK_FEATURES)


C_SRC = """/* file header */
#include <stdio.h>

int max3(int a, int b, int c) {
    int m = a;  /* start */
    // only a comment
    if (b > m) m = b;

    if (c > m && c != 0) {
        m = c;
    }
    return m;
}

static void hello(void) { printf("hi %d\\n", 42); }
"""


def test_c_function_metrics():
    rows = {fm.name: fm.metrics for fm in measure_c_source(C_SRC, "t.c")}
    assert set(rows) == {"max3", "hello"}
    m = rows["max3"]
    assert m["v(g)"] == 4  # if, if, &&
    assert m["loc"] == 10
    assert m["lOBlank"] == 1
    assert m["lOComment"] == 1  # "// only a comment"
    assert m["locCodeAndComment"] == 1  # "int m = a;  /* start */"
    assert m["lOCode"] == 8
    h = rows["hello"]
    assert h["v(g)"] == 1 and h["loc"] == 1
    assert h["uniq_Opnd"] == 4  # hello, printf, "hi %d\n", 42 (the function name is an operand)
    assert h["total_Op"] > 0 and h["v"] > 0


JAVA_SRC = """/* file header */
import java.util.List;

public class Stats {
    @Override
    public String toString() { return "Stats"; }

    static int countPositive(List<Integer> xs, int limit) {
        int n = 0;  // counter
        // only a comment

        for (int x : xs) {
            if (x > 0 && n < limit) {
                n++;
            }
        }
        return n == 0 ? -1 : n;
    }
}
"""


def test_java_method_metrics():
    rows = {fm.name: fm.metrics for fm in measure_java_source(JAVA_SRC, "Stats.java")}
    assert set(rows) == {"Stats.toString", "Stats.countPositive"}
    m = rows["Stats.countPositive"]
    assert m["v(g)"] == 5  # for, if, &&, ?:
    assert m["loc"] == 11
    assert m["lOBlank"] == 1
    assert m["lOComment"] == 1  # "// only a comment"
    assert m["locCodeAndComment"] == 1  # "int n = 0;  // counter"
    assert m["lOCode"] == 9
    t = rows["Stats.toString"]
    assert t["v(g)"] == 1 and t["loc"] == 1
    # operands: toString, "Stats"; String is a type name, so an operand as well
    assert t["uniq_Opnd"] == 3


def test_measure_tree_mixed_languages(tmp_path):
    (tmp_path / "a.c").write_text(C_SRC, encoding="utf-8")
    (tmp_path / "b.py").write_text(SRC, encoding="utf-8")
    (tmp_path / "Stats.java").write_text(JAVA_SRC, encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    df = measure_tree([tmp_path], root=tmp_path)
    assert set(df.language) == {"C/C++", "Python", "Java"}
    assert len(df) == 6
    assert set(df[df.language == "Java"].file) == {"Stats.java"}


@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
def test_risk_model_transfers_across_nasa_projects_and_ranks_our_code():
    nasa = nasa_training_data(RAW)
    auc = cross_project_auc(nasa)
    assert len(auc) == 4 and (auc.auc > 0.65).all()  # better than chance on unseen projects
    funcs = measure_tree(["src/qfs_sdp"], root=RAW.parents[1])
    scored = score_functions(funcs, nasa)
    assert scored.risk.between(0, 1).all()
    assert scored.risk.is_monotonic_decreasing
    # a long, branchy function must rank above a one-liner
    big = scored.loc[scored["v(g)"].idxmax(), "risk"]
    small = scored.loc[scored["loc"].idxmin(), "risk"]
    assert big > small


def test_function_with_column_zero_string_and_broken_file_are_handled(tmp_path):
    # a multi-line string starting at column 0 inside a method (as in matplotlib's
    # Animation.to_html5_video) must not break the per-function parse
    src = textwrap.dedent(
        """\
        class A:
            def f(self, x):
                tag = '''<video>
        </video>'''
                if x:
                    return tag
                return None
        """
    )
    rows = {fm.name: fm.metrics for fm in measure_source(src)}
    assert rows["A.f"]["v(g)"] == 2 and rows["A.f"]["loc"] == 6
    (tmp_path / "ok.py").write_text(src, encoding="utf-8")
    (tmp_path / "py2.py").write_text("def g():\n    print 'hi'\n", encoding="utf-8")
    df = measure_tree([tmp_path], root=tmp_path)
    assert set(df.function) == {"A.f"}
    assert [name for name, _ in df.attrs["skipped"]] == ["py2.py"]


def test_plot_points_merges_functions_on_the_same_spot():
    """The C and Java examples: 16 functions, but 3 pairs share (loc, v(g)) -> 13 chart points."""
    examples = RAW.parents[1] / "examples"
    funcs = measure_tree([examples], root=examples)
    scored = funcs.assign(risk=np.linspace(0.9, 0.1, len(funcs)))
    points = plot_points(scored)
    assert len(funcs) == 16 and len(points) == 13
    assert points.n.sum() == len(funcs)  # no function is lost
    assert not points.duplicated(["loc", "v(g)"]).any()
    pair = points[points.functions.str.contains("QuboSolver.energy")].iloc[0]
    assert pair.n == 2 and "c/qubo_solver.c: energy" in pair.functions
    merged = scored[(scored["loc"] == pair["loc"]) & (scored["v(g)"] == pair["v(g)"])]
    assert pair.risk == merged.risk.max()
    # long name lists are cut, with the number left over
    many = pd.DataFrame({"file": "f.c", "function": [f"g{i}" for i in range(12)], "line": 1,
                         "loc": 5, "v(g)": 2, "risk": 0.5})  # fmt: skip
    assert plot_points(many, max_names=8).functions.iloc[0].endswith("… +4")


def test_file_mi_matches_radon_and_skips_huge_data_statement(tmp_path):
    from radon.metrics import mi_visit

    from qfs_sdp.code_metrics import LONG_STATEMENT_LINES, file_maintainability

    (tmp_path / "code.py").write_text(SRC, encoding="utf-8")
    rows = ",\n".join(f"    ({i}, {i * i})" for i in range(LONG_STATEMENT_LINES + 5))
    (tmp_path / "table.py").write_text(f"TABLE = [\n{rows}\n]\n", encoding="utf-8")
    mi = file_maintainability([tmp_path], root=tmp_path).set_index("file")
    assert mi.loc["code.py", "maintainability_index"] == pytest.approx(mi_visit(SRC, multi=True))
    assert mi.loc["code.py", "note"] == ""
    assert np.isnan(mi.loc["table.py", "maintainability_index"])
    assert "veri tablosu" in mi.loc["table.py", "note"]


def test_function_returning_huge_literal_is_fast():
    import time

    from qfs_sdp.code_metrics import LONG_STATEMENT_LINES

    items = "\n".join(f"        'name{i}'," for i in range(4 * LONG_STATEMENT_LINES))
    src = f"def table():\n    return (\n{items}\n    )\n"
    t = time.perf_counter()
    rows = {fm.name: fm.metrics for fm in measure_source(src)}
    assert time.perf_counter() - t < 5  # radon's analyze alone needs much longer here
    assert rows["table"]["loc"] == 4 * LONG_STATEMENT_LINES + 3
    assert rows["table"]["lOCode"] == rows["table"]["loc"]


def test_zero_maintainability_gets_an_explanation(tmp_path):
    from qfs_sdp.code_metrics import file_maintainability

    branches = "\n".join(f"    if x == {i}:\n        y += {i} * x - {i}" for i in range(400))
    (tmp_path / "big.py").write_text(f"def f(x):\n    y = 0\n{branches}\n    return y\n",
                                     encoding="utf-8")  # fmt: skip
    row = file_maintainability([tmp_path], root=tmp_path).iloc[0]
    assert row.maintainability_index == 0.0
    assert "0'a sabitlendi" in row.note
