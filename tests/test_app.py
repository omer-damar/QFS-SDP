"""Tests for the demo flow module and the Streamlit app (AppTest, no browser)."""

import io
import zipfile
from pathlib import Path

import pytest

from qfs_sdp.code_metrics import write_sources
from qfs_sdp.data import SOURCES
from qfs_sdp.demo import METRIC_LABELS, run_qfs_demo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HAVE_PROMISE = all((RAW / f.relpath).exists() for f in SOURCES["promise"].values())
APP = str(ROOT / "app" / "streamlit_app.py")


def test_write_sources_keeps_code_and_stays_inside(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("proj/src/m.c", "int f(void) { return 1; }\n")
        zf.writestr("proj/README.md", "not code")
        zf.writestr("../../evil.py", "def f():\n    return 1\n")
    items = [
        ("a/b.py", b"def g():\n    return 2\n"),
        ("C:/Windows/x.java", b"class X { void f() {} }\n"),
        ("notes.txt", b"ignored"),
        ("code.zip", buf.getvalue()),
    ]
    written = write_sources(items, tmp_path)
    rel = sorted(p.relative_to(tmp_path).as_posix() for p in written)
    assert rel == ["Windows/x.java", "a/b.py", "evil.py", "proj/src/m.c"]
    assert all(tmp_path in p.resolve().parents for p in written)


@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
def test_qfs_demo_selects_k_and_matches_exact_optimum():
    res = run_qfs_demo("CM1", "promise", k=4, raw_dir=RAW)
    assert len(res.selected) == 4
    assert res.solver_is_optimal is True  # 21 metrics: brute force check runs
    assert list(res.comparison.columns) == list(METRIC_LABELS.values())
    assert len(res.comparison) == 2
    assert res.riskiest["hata olasılığı"].is_monotonic_decreasing


@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
def test_app_measures_example_and_runs_qfs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.radio(key="source").set_value("Hazır örnekler").run()
    at.selectbox[0].set_value("C ve Java örnekleri yan yana").run()
    at.button[0].click().run()  # "Ölç"
    assert not at.exception
    assert at.metric[0].value == "2" and at.metric[1].value == "16"  # 2 files, 16 functions
    form_button = [b for b in at.button if b.label == "Çalıştır"][0]
    form_button.click().run()
    assert not at.exception
    assert any(m.label == "QUBO enerjisi" for m in at.metric)


def test_vqc_demo_settings_match_config():
    from qfs_sdp.config import load_config
    from qfs_sdp.demo import VQC_QUBITS, VQC_SETTINGS

    qc = load_config(ROOT / "config.yaml")["qml"]
    assert VQC_QUBITS == qc["n_qubits"]
    assert VQC_SETTINGS == {key: qc[key] for key in VQC_SETTINGS}


@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
def test_vqc_demo_needs_four_metrics():
    with pytest.raises(ValueError, match="exactly 4"):
        run_qfs_demo("CM1", "promise", k=3, classifier="vqc", raw_dir=RAW)


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
def test_vqc_demo_trains_and_compares_on_same_metrics():
    res = run_qfs_demo("CM1", "promise", k=4, classifier="vqc", raw_dir=RAW)
    assert len(res.comparison) == 3 and res.comparison.index[0].startswith("VQC")
    assert 0.0 <= res.comparison.iloc[0]["AUC"] <= 1.0
    assert res.riskiest["hata olasılığı"].is_monotonic_decreasing
