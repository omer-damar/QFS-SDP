"""QFS-SDP desktop-style app: code quality measurement and the QFS demo in one window.

Start (from the project folder):  .venv\\Scripts\\python.exe -m streamlit run app/streamlit_app.py
or double-click uygulama.bat. The app runs on this computer only (localhost).

Türkçe özet: Üç sekme var.
    1. Kod kalitesi: dosya / klasör seç (veya yükle), "Ölç" de. Her fonksiyon için NASA verisindeki
       ölçüler (satır, McCabe, Halstead), dosya bakım puanı ve NASA modeline göre hata riski.
       C/C++ ve Java kodu için ayrıca "Derle ve karşılaştır": gerçek derleyicilerle (gcc, g++,
       javac) derleme ve McCabe değerinin GCC ve PMD ile karşılaştırılması.
    2. Kuantum özellik seçimi: not defterindeki akış. Veri seti, k / α ve çözücü (SA / QAOA) seç;
       seçilen metrikler, QUBO enerjisi, model karşılaştırması, en riskli modüller.
    3. Deney sonuçları: results/ klasöründeki ana grafikler (5×2 CV sonuçları).
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from qfs_sdp.code_metrics import (
    SUPPORTED_EXT,
    cross_project_auc,
    file_maintainability,
    measure_tree,
    nasa_training_data,
    plot_points,
    score_functions,
    write_sources,
)
from qfs_sdp.data import DATASETS
from qfs_sdp.demo import run_qfs_demo
from qfs_sdp.native_check import check_sources, tool_status

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RANK_TEXT = {"A": "basit", "B": "orta", "C": "karmaşık", "D": "çok karmaşık",
             "E": "aşırı karmaşık", "F": "bakımı çok zor"}  # fmt: skip
EXAMPLES = {
    "Bu projenin kendi kodu (Python)": [ROOT / "src" / "qfs_sdp", ROOT / "experiments"],
    "Örnek C çözücü (examples/c)": [ROOT / "examples" / "c"],
    "Örnek Java çözücü (examples/java)": [ROOT / "examples" / "java"],
    "C ve Java örnekleri yan yana": [ROOT / "examples"],
}
# Real open-source code we did not write (cJSON 1.7.19, MIT; Apache Commons Lang 3.17.0 CharRange,
# Apache 2.0), unchanged; see examples_external/README.md. Offered only where the folder exists.
EXTERNAL = ROOT / "examples_external"
if EXTERNAL.is_dir():
    EXAMPLES["Açık kaynak C ve Java: cJSON + Apache Commons Lang (135 fonksiyon)"] = [EXTERNAL]
SOLVERS = {"Simulated annealing (SA)": "simulated_annealing", "QAOA (kuantum simülatörü)": "qaoa"}
CLASSIFIERS = {"Lojistik regresyon": "logistic_regression", "Random forest": "random_forest",
               "Naive Bayes": "naive_bayes",
               "VQC (kuantum sınıflandırıcı, 4 kubit)": "vqc"}  # fmt: skip
FIGURES = [  # (file, research question, title)
    ("results/stats/cd_auc.png", "AS1", "Yöntemlerin ortalama sırası (AUC, Nemenyi)"),
    ("results/sweep/k_vs_auc.png", "AS1 · ek", "Seçilen metrik sayısı ve AUC"),
    ("results/solvers/qaoa_quality.png", "AS2", "QAOA çözüm kalitesi"),
    ("results/selection/frequency_heatmap.png", "AS3", "En sık seçilen metrikler"),
    ("results/qml/vqc_vs_classical.png", "AS4", "Kuantum sınıflandırıcı (VQC)"),
    ("results/replication/paper_vs_ours.png", "Replikasyon",
     "Borandağ ve ark. (2019) ile karşılaştırma"),
    ("results/own_code/own_code_quality.png", "Kod kalitesi",
     "Kendi kodumuzun ölçümü ve hata riski"),
]  # fmt: skip
STYLE = Path(__file__).with_name("style.css")
INK, SLATE, TEAL, GREY = "#1D1D1F", "#3E4C59", "#0F766E", "#D1D1D6"
RUST, AMBER = "#C2410C", "#D97706"
SANS = "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif"  # charts: the system font
SOLVER_NAMES = {v: k.split(" (")[0] for k, v in SOLVERS.items()}


# ------------------------------------------------------------------------------- look and feel
@alt.theme.register("qfs_sdp", enable=True)
def chart_theme() -> alt.theme.ThemeConfig:
    """Altair charts in the deck's colours and fonts (charts are drawn with theme=None)."""
    axis = {"labelColor": "#6E6E73", "titleColor": "#6E6E73", "labelFontSize": 12,
            "titleFontSize": 12, "titleFontWeight": 600, "gridColor": "#EDEDF0",
            "domainColor": GREY, "tickColor": GREY, "labelFont": SANS,
            "titleFont": SANS}  # fmt: skip
    return {"config": {
        "background": "transparent", "font": SANS,
        "view": {"stroke": None}, "axis": axis,
        "title": {"font": SANS, "fontSize": 15, "fontWeight": 700,
                  "color": INK, "anchor": "start", "offset": 12},
        "legend": {"labelColor": "#6E6E73", "titleColor": "#6E6E73", "labelFontSize": 12},
        "range": {"category": [TEAL, RUST, SLATE, AMBER, "#9AA5B1"]},
    }}  # fmt: skip


def chart(c: alt.Chart) -> None:
    st.altair_chart(c, width="stretch", theme=None)


def html_block(markup: str) -> None:
    # lang="tr": upper-case labels keep the dotted İ (CSS uses the language for case mapping)
    st.markdown(f'<div lang="tr">{markup}</div>', unsafe_allow_html=True)


def page_head(kicker: str, title: str, lead: str) -> None:
    html_block(f'<div class="qx-kicker">{kicker}</div><div class="qx-h1">{title}</div>'
               f'<p class="qx-lead">{lead}</p>')  # fmt: skip


def section(n: int, title: str, caption: str = "") -> None:
    cap = f'<div class="qx-sec-c">{caption}</div>' if caption else ""
    html_block(f'<div class="qx-sec"><div class="qx-sec-n">{n}</div><div>'
               f'<div class="qx-sec-t">{title}</div>{cap}</div></div>')  # fmt: skip


@contextmanager
def card(key: str, n: int | None = None, title: str = "", caption: str = ""):
    """A white rounded panel (one per section); its heading is drawn inside it."""
    with st.container(key=f"qxcard_{key}"):
        if title:
            section(n, title, caption)
        yield


def note(text: str, kind: str = "info") -> None:
    """A tinted callout; kind is 'ok', 'info' or 'warn'."""
    html_block(f'<div class="qx-note {kind}"><div>{text}</div></div>')


def empty_state(text: str) -> None:
    html_block(f'<div class="qx-empty">{text}</div>')


def bit_cells(names: list[str], selected: list[str] | set[str]) -> str:
    """The QUBO solution x in {0,1}^n: one cell per metric, filled when x_i = 1."""
    chosen = set(selected)
    return '<div class="qx-bits">' + "".join(
        f'<div class="qx-bit{" on" if n in chosen else ""}" title="{html.escape(n)}">'
        f'{1 if n in chosen else 0}</div>' for n in names) + "</div>"  # fmt: skip


def chips(items: list[str], cls: str = "") -> str:
    inner = "".join(f'<span class="qx-chip {cls}">{html.escape(i)}</span>' for i in items)
    return f'<div class="qx-chips">{inner}</div>'


def masthead(slot) -> None:
    """Title block; its bit string shows the last QUBO solution of the QFS tab."""
    res = st.session_state.get("qfs_result")
    if res is None:
        bits = bit_cells([f"metrik {i + 1}" for i in range(21)], []).replace(
            "qx-bits", "qx-bits idle", 1
        )
        cap = "x ∈ {0,1}ⁿ · her kare bir metrik · kuantum özellik seçimi çalışınca dolar"
    else:
        names = [str(n) for n in res.names]
        bits = bit_cells(names, res.selected)
        cap = (
            f"son çözüm · <b>{res.dataset}</b> · {SOLVER_NAMES.get(res.solver, res.solver)} · "
            f"{len(res.selected)}/{len(names)} metrik · enerji <b>{res.energy:.4f}</b>"
        )
    slot.markdown(f"""<div class="qx-mast" lang="tr">
<div>
  <div class="qx-eyebrow">QFS-SDP · Kod ölçümü ve hata tahmini aracı</div>
  <div class="qx-title">Yazılım Hata Tahmininde<br>Kuantum Özellik Seçimi</div>
  <p class="qx-sub">Kodu ölç, hataya en yatkın fonksiyonları bul; hangi metriklerin önemli
  olduğunu bir QUBO enerji problemi olarak çöz.</p>
  <div class="qx-people"><b>Python · C/C++ · Java</b><br>
  Qiskit · PennyLane · scikit-learn</div>
</div>
<div class="qx-mast-r">
  <div class="qx-eq">Q(x, α) = <span class="r">−α Σ I<sub>i</sub> x<sub>i</sub></span> +
  <span class="p">(1 − α) Σ R<sub>ij</sub> x<sub>i</sub> x<sub>j</sub></span></div>
  {bits}
  <div class="qx-cap">{cap}</div>
</div>
</div>""", unsafe_allow_html=True)  # fmt: skip


# A native Windows file / folder dialog in a separate process (tkinter must own its thread).
_DIALOG = r"""
import sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
if sys.argv[1] == "dir":
    print(filedialog.askdirectory(title="Ölçülecek klasörü seç") or "")
else:
    kinds = [("Kod dosyaları", "*.py *.c *.h *.cpp *.cc *.cxx *.hpp *.hh *.hxx *.java"),
             ("Tüm dosyalar", "*.*")]
    print("\n".join(filedialog.askopenfilenames(title="Ölçülecek dosyaları seç", filetypes=kinds)))
"""


def pick_paths(kind: str) -> list[str]:
    """Open the system dialog ('dir' or 'files') and return the chosen paths."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(
        [sys.executable, "-c", _DIALOG, kind], capture_output=True, env=env, timeout=900
    )
    text = out.stdout.decode("utf-8", errors="replace")
    return [line.strip() for line in text.splitlines() if line.strip()]


@st.cache_data(show_spinner=False)
def nasa_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    nasa = nasa_training_data(RAW)
    return nasa, cross_project_auc(nasa)


@st.cache_data(show_spinner=False)
def qfs_demo(**kwargs):
    return run_qfs_demo(raw_dir=RAW, **kwargs)


def measure(paths: list[Path], root: Path) -> dict:
    bar = st.progress(0.0, text="Fonksiyonlar ölçülüyor…")

    def step(stage: str, start: float):
        def update(done: int, total: int, name: str) -> None:
            bar.progress(start + 0.5 * done / total, text=f"{stage} ({done}/{total}): {name}")

        return update

    funcs = measure_tree(paths, root=root, progress=step("Fonksiyonlar ölçülüyor", 0.0))
    skipped = funcs.attrs.get("skipped", [])
    if funcs.empty:
        bar.empty()
        return {"empty": True, "skipped": skipped}
    mi = file_maintainability(paths, root=root, progress=step("Bakım puanı hesaplanıyor", 0.5))
    nasa, auc = nasa_data()
    bar.empty()
    return {
        "empty": False,
        "paths": paths,
        "root": root,
        "skipped": skipped,
        "funcs": funcs,
        "mi": mi,
        "scored": score_functions(funcs, nasa),
        "nasa": nasa,
        "auc": auc,
    }


def common_root(paths: list[Path]) -> Path:
    """Folder above the chosen paths, so file names are shown as 'folder/file.py'."""
    parents = [p.parent for p in paths]
    return Path(os.path.commonpath([str(p) for p in parents])) if parents else ROOT


# ---------------------------------------------------------------------------- code quality tab
def _pick_from_computer() -> tuple[list[Path], Path]:
    """Folder/file picker buttons plus an editable path box; returns (existing paths, root)."""
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Klasör seç…", icon=":material/folder_open:", width="stretch"):
        st.session_state.picked = pick_paths("dir")
    if c2.button("Dosya seç…", icon=":material/description:", width="stretch"):
        st.session_state.picked = pick_paths("files")
    typed = st.text_input(
        "Seçilen yol (elle de yazabilir ya da Explorer'dan yapıştırabilirsin; birden çok yol "
        "için aralarına ; koy)",
        value="; ".join(st.session_state.get("picked", [])),
    )
    paths = [Path(t.strip().strip('"')) for t in typed.split(";") if t.strip()]
    missing = [p for p in paths if not p.exists()]
    if missing:
        st.error("Bulunamadı: " + ", ".join(str(p) for p in missing))
        return [], ROOT
    return paths, (common_root(paths) if paths else ROOT)


def _pick_uploads() -> list:
    """Drag-and-drop upload of files (or a .zip) or of a whole folder."""
    mode = st.radio("Yükleme türü", ["Dosyalar (.zip de olur)", "Klasör"], horizontal=True)
    as_files = mode.startswith("Dosya")
    exts = sorted(e.lstrip(".") for e in SUPPORTED_EXT) + ["zip"]
    files = st.file_uploader(
        "Kod dosyalarını sürükle bırak",
        type=exts if as_files else None,
        accept_multiple_files=True if as_files else "directory",
    )
    return files or []


def _run_measurement(paths: list[Path], uploads: list, root: Path) -> None:
    """Measure the chosen paths (uploads are first copied to a temporary folder)."""
    if uploads:
        tmp = Path(tempfile.mkdtemp(prefix="olcum_"))
        if write_sources([(f.name, f.getvalue()) for f in uploads], tmp):
            paths, root = [tmp], tmp
        else:
            st.warning("Yüklenenler arasında Python, C/C++ veya Java dosyası yok.")
    if paths:
        st.session_state.code_report = measure(paths, root)
        st.session_state.native_report = None  # belongs to the previous measurement


def code_quality_tab() -> None:
    page_head(
        "Kod metrikleri ve hata tahmini",
        "Kod kalitesi ölçümü ve hata riski",
        "Python, C/C++ ve Java kodundaki her fonksiyon için NASA verisindeki ölçüler hesaplanır: "
        "satır sayısı, McCabe karmaşıklığı, Halstead. Dört NASA projesiyle eğitilen model "
        "fonksiyonları hata riskine göre sıralar. Araçlar: radon (Python), lizard (C/C++, Java).",
    )
    with card("code_in"):
        source = st.radio(
            "Ne ölçülsün?",
            ["Bilgisayardan seç", "Dosya veya klasör yükle", "Hazır örnekler"],
            horizontal=True,
            key="source",
        )
        paths: list[Path] = []
        uploads: list = []
        root = ROOT
        if source == "Bilgisayardan seç":
            paths, root = _pick_from_computer()
        elif source == "Dosya veya klasör yükle":
            uploads = _pick_uploads()
        else:
            paths = EXAMPLES[st.selectbox("Örnek", list(EXAMPLES))]

        if st.button("Ölç", type="primary", icon=":material/play_arrow:",
                     disabled=not (paths or uploads)):  # fmt: skip
            _run_measurement(paths, uploads, root)
    report = st.session_state.get("code_report")
    if report is None:
        empty_state("Bir dosya ya da klasör seç, istersen <b>Hazır örnekler</b>'den birini al; "
                    "sonra <b>Ölç</b>'e bas. Ölçüm bu bilgisayarda yapılır, kod dışarı "
                    "gönderilmez.")  # fmt: skip
        return
    show_skipped(report["skipped"])
    if report["empty"]:
        st.warning("Seçilen yerde ölçülecek fonksiyon bulunamadı.")
        return
    show_report(report)
    native_check_section(report)


def show_skipped(skipped: list[tuple[str, str]]) -> None:
    """Files that could not be parsed (e.g. Python 2 code) are listed, not fatal."""
    if not skipped:
        return
    note(f"{len(skipped)} dosya ayrıştırılamadığı için atlandı (ör. Python 2 ya da hatalı "
         "sözdizimi). Diğer dosyalar ölçüldü.", "warn")  # fmt: skip
    with st.expander("Atlanan dosyalar"):
        st.dataframe(pd.DataFrame(skipped, columns=["dosya", "neden"]), hide_index=True)


def column_labels() -> dict:
    """Turkish, readable column headers for the measurement tables."""
    cc = st.column_config
    return {
        "file": cc.TextColumn("dosya", width="large"),
        "language": cc.TextColumn("dil", width="small"),
        "function": cc.TextColumn("fonksiyon", width="medium"),
        "line": cc.NumberColumn("satır no", format="%d", width="small"),
        "loc": cc.NumberColumn("satır sayısı", help="Fonksiyonun toplam satırı (loc)",
                               width="small"),
        "v(g)": cc.NumberColumn("karmaşıklık", help="McCabe döngüsel karmaşıklığı v(g)",
                                width="small"),
        "cc_rank": cc.TextColumn("derece", help="McCabe derecesi: A (1–5) en basit, F en zor",
                                 width="small"),
        "risk": cc.ProgressColumn("hata riski", min_value=0, max_value=1, format="%.2f",
                                  help="NASA modeline göre hatalı olma olasılığı"),
        "maintainability_index": cc.ProgressColumn("bakım puanı", min_value=0, max_value=100,
                                                   format="%.1f",
                                                   help="Maintainability Index; 20 üstü iyi"),
        "mi_rank": cc.TextColumn("derece", help="A: 20–100, B: 10–19, C: 0–9", width="small"),
        "sloc": cc.NumberColumn("kod satırı", format="%d", width="small"),
        "note": cc.TextColumn("not", width="large"),
    }  # fmt: skip


def show_report(r: dict) -> None:
    funcs, mi, scored, nasa, auc = r["funcs"], r["mi"], r["scored"], r["nasa"], r["auc"]
    labels = column_labels()

    st.write("")
    c = st.columns(5)
    c[0].metric("Dosya", funcs.file.nunique())
    c[1].metric("Fonksiyon", len(funcs))
    c[2].metric(
        "Ortanca satır",
        f"{funcs['loc'].median():.0f}",
        help=f"NASA modülleri: {nasa['loc'].median():.0f}",
    )
    c[3].metric(
        "Ortanca karmaşıklık",
        f"{funcs['v(g)'].median():.0f}",
        help=f"NASA modülleri: {nasa['v(g)'].median():.0f}",
    )
    c[4].metric("Karmaşıklık > 10", f"%{100 * (funcs['v(g)'] > 10).mean():.0f}",
                help=f"NASA: %{100 * (nasa['v(g)'] > 10).mean():.0f}")  # fmt: skip
    show_language_notes(set(funcs.language), auc)

    with card("code_1", 1, "Fonksiyonların karmaşıklığı ve dosyaların bakım puanı",
              "McCabe derecesi A (1–5) en basit, F en zor. Bakım puanı (Maintainability Index) "
              "0–100; en düşük puanlı dosyalar tablonun üstünde."):  # fmt: skip
        left, right = st.columns([1, 2], gap="large")
        with left:
            ranks = funcs.cc_rank.value_counts().reindex(list("ABCDEF"), fill_value=0)
            ranks = ranks[ranks > 0].rename_axis("derece").reset_index(name="fonksiyon")
            ranks["açıklama"] = ranks.derece.map(RANK_TEXT)
            chart(
                alt.Chart(ranks, title="McCabe derecesi")
                .mark_bar(color=SLATE, cornerRadiusEnd=4, size=34)
                .encode(x=alt.X("derece:N", sort=list("ABCDEF"), title=None,
                                axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                        y=alt.Y("fonksiyon:Q", title="fonksiyon sayısı"),
                        tooltip=["derece", "açıklama", "fonksiyon"])
                .properties(height=300)
            )  # fmt: skip
        with right:
            noted = mi[mi.note != ""]
            table = mi.sort_values("maintainability_index").drop(
                columns=[] if len(noted) else ["note"]
            )
            st.dataframe(table, hide_index=True, column_config=labels,
                         height=min(36 * (len(table) + 1) + 3, 360))  # fmt: skip
            n_zero = int((mi.maintainability_index == 0).sum())
            n_skip = int(mi.maintainability_index.isna().sum())
            if n_zero:
                st.caption(f"{n_zero} dosyanın puanı 0: dosya o kadar büyük ve karmaşık ki formül "
                           "0'ın altına düşüyor; radon ve Visual Studio bunu 0'a sabitler (hata "
                           "değil, 'ölçeğin altında' demek).")  # fmt: skip
            if n_skip:
                st.caption(f"{n_skip} dosyada yüzlerce satırlık tek bir veri ifadesi var; bu "
                           "dosyaların bakım puanı hesaplanmadı.")  # fmt: skip

    with card("code_2", 2, "En riskli fonksiyonlar",
              "NASA modeline göre hatalı olma olasılığı en yüksek fonksiyonlar; test emeği önce "
              "bunlara."):  # fmt: skip
        top = st.columns([1, 2])[0].slider(
            "Kaç fonksiyon gösterilsin?", 5, max(5, min(50, len(scored))), 10
        )
        cols = ["file", "function", "line", "loc", "v(g)", "cc_rank", "risk"]
        if funcs.language.nunique() > 1:
            cols.insert(1, "language")
        st.dataframe(scored[cols].head(top), hide_index=True, column_config=labels)

    with card("code_3", 3, "Boyut, karmaşıklık ve risk",
              "Her nokta bir fonksiyon; sağa ve yukarı gittikçe büyük ve karmaşık, koyulaştıkça "
              "riskli. Satır sayısı ve karmaşıklığı aynı olan fonksiyonlar tek noktada birleşir; "
              "nokta büyüdükçe orada daha çok fonksiyon var. Fareyle üstüne gel: hepsinin "
              "adı."):  # fmt: skip
        points = plot_points(scored).assign(label=lambda d: "×" + d.n.astype(str))
        size_max = max(2, int(points.n.max()))
        x = alt.X(
            "loc:Q",
            title="satır sayısı (log ölçek)",
            scale=alt.Scale(type="log", nice=True),
            axis=alt.Axis(grid=False),
        )
        y = alt.Y("v(g):Q", title="McCabe karmaşıklığı", scale=alt.Scale(nice=True))
        dots = (
            alt.Chart(points)
            .mark_circle(opacity=0.85, stroke="white", strokeWidth=0.8)
            .encode(
                x=x,
                y=y,
                size=alt.Size(
                    "n:Q",
                    legend=None,
                    scale=alt.Scale(
                        domain=[1, size_max], range=[70, min(70 + 180 * (size_max - 1), 900)]
                    ),
                ),
                color=alt.Color(
                    "risk:Q",
                    title="hata riski",
                    scale=alt.Scale(range=["#C9D3DC", AMBER, RUST], interpolate="rgb"),
                ),
                tooltip=[
                    alt.Tooltip("n:Q", title="fonksiyon sayısı"),
                    alt.Tooltip("functions:N", title="fonksiyonlar"),
                    alt.Tooltip("loc:Q", title="satır sayısı"),
                    alt.Tooltip("v(g):Q", title="karmaşıklık"),
                    alt.Tooltip("risk:Q", title="en yüksek risk", format=".2f"),
                ],
            )
        )
        shared = points[points.n > 1]
        layers = dots
        if 0 < len(shared) <= 6:  # "×n" labels only while they cannot crowd each other
            layers = dots + (
                alt.Chart(shared)
                .mark_text(align="left", dx=10, dy=-9, fontSize=12, fontWeight=600, color=SLATE)
                .encode(x=x, y=y, text="label:N")
            )
        chart(layers.properties(height=380))
        if len(shared):
            st.caption(f"{len(scored)} fonksiyon, {len(points)} noktada: {len(shared)} noktada "
                       f"birden çok fonksiyon üst üste ({int(shared.n.sum())} "
                       "fonksiyon).")  # fmt: skip

        with st.expander("Tüm ölçümler (Halstead dahil)"):
            st.dataframe(scored.round(3), hide_index=True, column_config=labels)
        st.download_button(
            "Tüm ölçümleri CSV olarak indir",
            scored.round(4).to_csv(index=False).encode("utf-8-sig"),
            file_name="kod_olcumu.csv",
            mime="text/csv",
        )


def show_language_notes(langs: set[str], auc: pd.DataFrame) -> None:
    lo, hi = auc.auc.min(), auc.auc.max()
    if "C/C++" in langs:
        note(f"<b>C/C++:</b> Model NASA'nın C/C++ projelerinden öğrendi; aynı dil olduğu için "
             f"doğrudan uygulanabilir (görmediği NASA projelerinde AUC {lo:.2f}–{hi:.2f}).",
             "ok")  # fmt: skip
    if "Java" in langs:
        note("<b>Java:</b> Model C/C++ kodundan öğrendi. Satır ve dallanma kuralları C ile aynı, "
             "ama sonuç 'dikkat edilecek fonksiyonlar' listesidir, kesin hata tahmini "
             "değildir.")  # fmt: skip
    if "Python" in langs:
        note("<b>Python:</b> Model C/C++ kodundan öğrendi; sonuç 'dikkat edilecek fonksiyonlar' "
             "listesidir, kesin hata tahmini değildir.")  # fmt: skip


# ------------------------------------------------------- compiler and independent-tool check
TOOL_LABELS = {"gcc": "GCC (C)", "g++": "g++ (C++)", "javac": "javac (Java)", "pmd": "PMD (Java)"}
RESULT_ICON = {
    "aynı": "✔ aynı",
    "farklı": "✘ farklı",
    "PMD tanımı": "≈ PMD tanımı",
    "yalnızca bizde": "– yalnızca bizde",
    "yalnızca GCC'de": "– yalnızca GCC'de",
}


def native_check_section(report: dict) -> None:
    """Compile the measured C/C++ and Java code and compare McCabe with GCC and PMD."""
    if not set(report["funcs"].language) & {"C/C++", "Java"}:
        return
    with card("code_4", 4, "Derleyici ve bağımsız araç kontrolü",
              "Seçilen kod gerçek derleyicilerle derlenir (program çalıştırılmaz). C "
              "fonksiyonlarının McCabe değeri GCC'nin kurduğu kontrol akış grafiğinden "
              "(M = E − N + 2), Java metotlarınınki bağımsız bir araçla (PMD) hesaplanır ve "
              "yukarıdaki ölçümle karşılaştırılır."):  # fmt: skip
        _native_body(report)


def _native_body(report: dict) -> None:
    status = tool_status()
    tools = "".join(f'<span class="qx-chip tool{"" if path else " off"}">{TOOL_LABELS[k]}</span>'
                    for k, path in status.items())  # fmt: skip
    html_block(f'<div class="qx-chips">{tools}</div>')
    missing = [TOOL_LABELS[k] for k, path in status.items() if path is None]
    if missing:
        st.caption("Üstü çizili araçlar kurulu değil; onların kontrolü atlanır.")
    if st.button("Derle ve karşılaştır", icon=":material/build:",
                 disabled=all(v is None for v in status.values())):  # fmt: skip
        bar = st.progress(0.0, text="Başlıyor…")
        work = Path(tempfile.mkdtemp(prefix="derleme_"))
        try:
            st.session_state.native_report = check_sources(
                report["paths"], report["root"], work,
                progress=lambda f, text: bar.progress(min(max(f, 0.0), 1.0), text=text),
            )  # fmt: skip
        finally:
            bar.empty()
            shutil.rmtree(work, ignore_errors=True)
    res = st.session_state.get("native_report")
    if res is None:
        empty_state("<b>Derle ve karşılaştır</b>'a bas: birkaç saniye sürer, büyük klasörlerde "
                    "daha uzun.")  # fmt: skip
        return
    show_native(res)


def show_native(res: dict) -> None:
    if res["versions"]:
        st.caption("Kullanılan araçlar: " + " · ".join(res["versions"].values()))
    comp = res["compile"]
    html_block('<div class="qx-subh">Derleme <span>uyarılar açık: -Wall -Wextra, -Xlint:all</span>'
               "</div>")  # fmt: skip
    if comp.empty:
        st.caption("Derlenecek kaynak dosya yok (yalnızca başlık dosyaları seçilmiş olabilir).")
    else:
        done = comp[comp.ok.notna()]
        c = st.columns(3)
        c[0].metric("Hatasız derlenen", f"{int((done.ok == True).sum())}/{len(comp)}")  # noqa: E712
        c[1].metric("Hata", int(done.errors.sum()))
        c[2].metric("Uyarı", int(done.warnings.sum()))
        table = comp.assign(ok=comp.ok.map({True: "✔ derlendi", False: "✘ hata var"})
                            .fillna("– derleyici yok"))  # fmt: skip
        st.dataframe(
            table[["file", "language", "compiler", "ok", "errors", "warnings"]],
            hide_index=True,
            column_config={
                "file": st.column_config.TextColumn("dosya", width="large"),
                "language": "dil", "compiler": "derleyici", "ok": "sonuç",
                "errors": st.column_config.NumberColumn("hata", format="%d"),
                "warnings": st.column_config.NumberColumn("uyarı", format="%d"),
            },
        )  # fmt: skip
        if res["messages"]:
            with st.expander(f"Derleyici mesajları ({len(res['messages'])} dosya)"):
                for name, text in res["messages"].items():
                    st.markdown(f"`{name}`")
                    st.code(text, language=None)
        if (comp[comp.language == "Java"].ok == False).any():  # noqa: E712
            st.caption("javac bir dosyada hata bulunca diğer Java dosyalarının bazı "
                       "kontrollerini yapmayabilir; hatayı düzeltip yeniden çalıştırınca tam "
                       "liste gelir.")  # fmt: skip

    html_block('<div class="qx-subh">McCabe karmaşıklığı <span>bizim ölçüm ve bağımsız ölçüm'
               "</span></div>")  # fmt: skip
    c_df, j_df = res["c"], res["java"]
    cols = st.columns(2)
    with cols[0]:
        if c_df is None or c_df.empty:
            st.caption("C (.c) dosyası yok ya da GCC kurulu değil.")
        else:
            both = c_df[c_df.result.isin(["aynı", "farklı"])]
            same = int((both.result == "aynı").sum())
            st.metric("C fonksiyonu, GCC ile aynı",
                      f"{same}/{len(both)} (%{100 * same / max(len(both), 1):.0f})")  # fmt: skip
            extra = len(c_df) - len(both)
            if extra:
                st.caption(f"{extra} fonksiyon yalnızca bir tarafta var (#ifdef, başlık dosyası "
                           "ya da makro); karşılaştırmaya girmedi.")  # fmt: skip
    with cols[1]:
        if j_df is None or j_df.empty:
            st.caption("Java dosyası yok ya da PMD kurulu değil.")
        else:
            same = int((j_df.result == "aynı").sum())
            rules = int(j_df.result.isin(["aynı", "PMD tanımı"]).sum())
            st.metric("Java metodu, PMD ile aynı",
                      f"{same}/{len(j_df)} (%{100 * same / len(j_df):.0f})")  # fmt: skip
            st.caption(f"PMD'nin iki tanım farkı düzeltilince: {rules}/{len(j_df)} "
                       f"(%{100 * rules / len(j_df):.0f}).")  # fmt: skip
    failures = [("C dosyası GCC ile derlenemediği için karşılaştırılamadı", res["c_failed"]),
                ("Java dosyası PMD tarafından okunamadı", res["pmd_errors"])]  # fmt: skip
    for title, failed in failures:
        if failed:
            note(f"{len(failed)} {title}.", "warn")
            st.dataframe(pd.DataFrame(failed, columns=["dosya", "ilk hata"]), hide_index=True)

    table = native_comparison_table(c_df, j_df)
    if table.empty:
        return
    diff = table[table.sonuç != RESULT_ICON["aynı"]]
    if len(diff):
        st.markdown(f"Farklı çıkan {len(diff)} fonksiyon ve kaynak koddan okunan olası neden:")
        st.dataframe(diff, hide_index=True, column_config={
            "dosya": st.column_config.TextColumn(width="medium"),
            "olası neden": st.column_config.TextColumn(width="large")})  # fmt: skip
    else:
        note("Tüm fonksiyonlarda bizim McCabe değerimiz bağımsız ölçümle aynı.", "ok")
    with st.expander("Neden farklı çıkabilir?"):
        st.markdown(
            "- **C, GCC:** derleyici kaynak metinde görünmeyeni görür: makrolar açılınca `&&` / "
            "`||` ya da `if` olabilir; `#ifdef` bloklarından yalnızca biri derlenir; aynı gövdeye "
            "giden art arda `case` etiketleri birleştirilir; `x ? 1 : 0` gibi ifadeler dalsız "
            "işleme çevrilir. NASA verisindeki ölçüler de kaynak koddan hesaplandığı için bizim "
            "yöntemimiz NASA ile tutarlıdır.\n"
            "- **Java, PMD:** PMD her `throw` için +1 ekler ve `return a && b` gibi koşul "
            "dışındaki `&&` / `||`'yi saymaz (McCabe / NASA tanımında tersi). Bu iki fark "
            "düzeltilince eşleşenler **≈ PMD tanımı** olarak gösterilir."
        )
    with st.expander(f"Tüm karşılaştırma ({len(table)} fonksiyon)"):
        st.dataframe(table, hide_index=True)
    st.download_button(
        "Karşılaştırmayı CSV olarak indir",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="mccabe_karsilastirma.csv",
        mime="text/csv",
    )


def native_comparison_table(c_df: pd.DataFrame | None, j_df: pd.DataFrame | None) -> pd.DataFrame:
    """One Turkish table for both languages: file, function, line, ours, independent, result."""
    parts = []
    if c_df is not None and not c_df.empty:
        parts.append(pd.DataFrame({
            "dosya": c_df.file, "fonksiyon": c_df.function, "satır no": c_df.line,
            "bizim": c_df.our_cc, "bağımsız": c_df.gcc_cc, "araç": "GCC",
            "sonuç": c_df.result.map(RESULT_ICON), "olası neden": c_df.hint}))  # fmt: skip
    if j_df is not None and not j_df.empty:
        parts.append(pd.DataFrame({
            "dosya": j_df.file, "fonksiyon": j_df.method, "satır no": j_df.line,
            "bizim": j_df.our_cc, "bağımsız": j_df.pmd_cc, "araç": "PMD",
            "sonuç": j_df.result.map(RESULT_ICON), "olası neden": j_df.hint}))  # fmt: skip
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["satır no"] = out["satır no"].astype("Int64")
    out["bizim"] = out["bizim"].astype("Int64")
    out["bağımsız"] = out["bağımsız"].astype("Int64")
    return out


# ------------------------------------------------------------------------------------ QFS tab
def qfs_tab() -> None:
    page_head(
        "Kuantum özellik seçimi (QFS)",
        "Metrik seçimini bir enerji problemi olarak çöz",
        "Not defterindeki akış tek ekranda: önem (I) ve tekrar (R) → QUBO ve α → çözücü → model → "
        "en riskli modüller. Gösterim için veri bir kez %70/%30 bölünür; ana sonuçlar 5×2 "
        "çapraz doğrulamadan gelir.",
    )
    with st.form("qfs"):
        c = st.columns(4)
        dataset = c[0].selectbox("Veri seti", list(DATASETS))
        version = c[1].selectbox(
            "Sürüm",
            ["mdp_clean_d2", "promise"],
            format_func=lambda v: {"mdp_clean_d2": "temiz (Shepperd D'')",
                                   "promise": "orijinal PROMISE"}[v],
        )  # fmt: skip
        solver = SOLVERS[c[2].selectbox("Çözücü", list(SOLVERS))]
        classifier = CLASSIFIERS[c[3].selectbox("Sınıflandırıcı", list(CLASSIFIERS))]
        c = st.columns(4)
        use_alpha = c[0].toggle("α'yı elle ver", value=False)
        k = c[1].number_input("Seçilecek metrik sayısı k", 1, 15, 4, disabled=use_alpha)
        alpha = c[2].number_input("α", 0.0, 1.0, 0.98, step=0.005, format="%.3f",
                                  disabled=not use_alpha)  # fmt: skip
        qubits = c[3].number_input("QAOA kubit sayısı", 4, 12, 10,
                                   help="Yalnızca QAOA: en önemli bu kadar metrik")  # fmt: skip
        reps = st.slider("QAOA devre derinliği p", 1, 3, 2)
        go = st.form_submit_button("Çalıştır", type="primary", icon=":material/play_arrow:")
    if go and classifier == "vqc" and (use_alpha or int(k) != 4):
        st.error("VQC 4 kubitlik: her kubite bir metrik düşer. α'yı elle verme ve k = 4 seç.")
        go = False
    if go:
        msg = "QAOA simülatörde çalışıyor (10 kubitte ~10 saniye)…" if solver == "qaoa" else (
            "Çalışıyor…")  # fmt: skip
        if classifier == "vqc":
            msg = "Kuantum sınıflandırıcı (VQC) simülatörde eğitiliyor (20 epok, ~30–60 saniye)…"
        with st.spinner(msg):
            st.session_state.qfs_result = qfs_demo(
                dataset=dataset, version=version, k=int(k),
                alpha=float(alpha) if use_alpha else None, solver=solver,
                qaoa_qubits=int(qubits), qaoa_reps=int(reps), classifier=classifier,
            )  # fmt: skip
    res = st.session_state.get("qfs_result")
    if res is None:
        empty_state("Ayarları seçip <b>Çalıştır</b>'a bas. Benzetilmiş tavlama birkaç saniye, QAOA "
                    "10–20 saniye, VQC 30–60 saniye sürer. Çözüm, üstteki şeritte de görünür: "
                    "her kare bir metrik, dolu kare seçilen metrik.")  # fmt: skip
        return
    show_qfs(res)


def show_qfs(res) -> None:
    c = st.columns(4)
    c[0].metric("Modül", res.n_modules)
    c[1].metric("Metrik", res.n_metrics)
    c[2].metric("Hatalı oranı", f"%{100 * res.defect_rate:.1f}")
    c[3].metric("QUBO boyutu", f"{len(res.names)} metrik", help=f"2^{len(res.names)} olası seçim")

    with card("qfs_1", 1, "Önem (I) ve tekrar (R)",
              "I: metrik ile hata etiketi arasındaki karşılıklı bilgi. R: iki metrik arasındaki "
              "karşılıklı bilgi. İkisi de yalnızca eğitim verisinden hesaplanır."):  # fmt: skip
        names = [str(n) for n in res.names]
        imp = pd.DataFrame(
            {
                "metrik": names,
                "önem": res.importance,
                "durum": ["seçildi" if n in res.selected else "seçilmedi" for n in names],
            }
        )
        height = max(280, 22 * len(names))  # one readable label per metric
        left, right = st.columns([1, 1.25])
        with left:
            chart(
                alt.Chart(imp, title="Önem Iᵢ  ·  yeşil: seçilen metrik")
                .mark_bar(cornerRadiusEnd=3)
                .encode(x=alt.X("önem:Q"), y=alt.Y("metrik:N", sort="-x", title=None,
                                                  axis=alt.Axis(labelOverlap=False)),
                        color=alt.Color("durum:N", scale=alt.Scale(domain=["seçildi", "seçilmedi"],
                                        range=[TEAL, GREY]), legend=None),
                        tooltip=["metrik", alt.Tooltip("önem:Q", format=".4f"), "durum"])
                .properties(height=height)
            )  # fmt: skip
        red = pd.DataFrame(
            [(a, b, float(res.redundancy[i, j])) for i, a in enumerate(names)
             for j, b in enumerate(names)],
            columns=["metrik_i", "metrik_j", "R"],
        )  # fmt: skip
        axis = alt.Axis(labelFontSize=9, labelOverlap=False)
        with right:
            chart(
                alt.Chart(red, title="Tekrar Rᵢⱼ  ·  koyu: birbirinin tekrarı").mark_rect()
                .encode(x=alt.X("metrik_j:N", sort=names, title=None, axis=axis),
                        y=alt.Y("metrik_i:N", sort=names, title=None, axis=axis),
                        color=alt.Color("R:Q", scale=alt.Scale(range=["#F4F6F8", "#8A9BA8", INK])),
                        tooltip=["metrik_i", "metrik_j", alt.Tooltip("R:Q", format=".3f")])
                .properties(height=height)
            )  # fmt: skip

    with card("qfs_2", 2, "QUBO, α ve çözüm",
              "Önemli metriği seçmek enerjiyi düşürür, birbirinin tekrarı iki metriği birlikte "
              "seçmek yükseltir. Çözücü en düşük enerjili seçimi arar."):  # fmt: skip
        st.latex(r"Q(x,\alpha) = -\alpha \sum_i I_i x_i + (1-\alpha) \sum_{i,j} R_{ij} x_i x_j")
        c = st.columns(3)
        c[0].metric("α", f"{res.alpha:.5f}")
        c[1].metric("QUBO enerjisi", f"{res.energy:.5f}")
        c[2].metric("Seçilen metrik", len(res.selected))
        lines = []
        if res.exact_energy is not None:
            ok = res.solver_is_optimal
            verdict = ("<b>çözücü kesin optimumu buldu</b>" if ok
                       else '<b class="bad">çözücü optimumdan farklı</b>')  # fmt: skip
            lines.append(f"Kaba kuvvet (tüm 2<sup>{len(names)}</sup> seçim) enerjisi "
                         f"{res.exact_energy:.5f} → {verdict}")  # fmt: skip
        else:
            lines.append(f"{len(names)} metrikte kaba kuvvet kontrolü yapılmaz (2<sup>{len(names)}"
                         "</sup> olasılık); QAOA modunda ya da orijinal PROMISE sürümünde "
                         "yapılır.")  # fmt: skip
        if res.qaoa_optimum_probability is not None:
            lines.append(f"QAOA'da optimumun tek ölçümde gelme olasılığı "
                         f"<b>%{100 * res.qaoa_optimum_probability:.2f}</b> · rastgele tahmin "
                         f"%{100 / 2 ** len(names):.2f}")  # fmt: skip
        html_block(
            '<div class="qx-card"><div class="qx-kicker">'
            "çözüm vektörü x · her kare bir metrik</div>"
            f'<div style="margin:.7rem 0 .8rem">{bit_cells(names, res.selected)}</div>'
            + (chips(list(res.selected)) if res.selected else "<i>Hiç metrik seçilmedi.</i>")
            + "".join(f'<div class="qx-verdict">{line}</div>' for line in lines) + "</div>"
        )  # fmt: skip
        if res.alpha_history is not None:
            with st.expander(f"α ikili araması ({len(res.alpha_history)} adım)"):
                st.dataframe(res.alpha_history.round(5), hide_index=True)

    with card("qfs_3", 3, "Model: seçilen metrikler ve tüm metrikler",
              "Aynı sınıflandırıcı önce yalnızca seçilen metriklerle, sonra tüm metriklerle "
              "eğitilir; ikisi aynı test verisinde ölçülür."):  # fmt: skip
        if any(str(i).startswith("VQC") for i in res.comparison.index):
            st.caption("VQC: seçilen 4 metrik 4 kubite açı olarak kodlanır, devre (Acar & Yılmaz "
                       "2021) simülatörde eğitilir. Aynı 4 metrikle lojistik regresyon klasik "
                       "karşılaştırmadır.")  # fmt: skip
        st.dataframe(res.comparison.round(3))

    with card(
        "qfs_4",
        4,
        "En riskli modüller",
        "Test verisindeki modüller, modelin verdiği hata olasılığına göre sıralanır.",
    ):
        if res.riskiest.empty:
            note("Hiç metrik seçilmedi; α'yı büyüt.", "warn")
            return
        hit = (res.riskiest["gerçekte hatalı mı?"] == "EVET").sum()
        note(f"En riskli <b>{len(res.riskiest)}</b> modülden <b>{hit}</b> tanesi gerçekten hatalı.",
             "ok" if hit else "info")  # fmt: skip
        st.dataframe(
            res.riskiest.round(3),
            hide_index=True,
            column_config={"hata olasılığı": st.column_config.ProgressColumn(
                "hata olasılığı", min_value=0, max_value=1, format="%.3f")},
        )  # fmt: skip


# --------------------------------------------------------------------------------- report tab
def report_tab() -> None:
    page_head(
        "Sonuçlar · 5×2 çapraz doğrulama",
        "Deney sonuçlarının grafikleri",
        "Grafikler results/ klasöründeki sonuç dosyalarından gelir. Hepsi tek komutla "
        "yeniden üretilir: "
        "<code>python experiments/run_all.py --config config.yaml</code>",
    )
    figures = [(ROOT / rel, k, t) for rel, k, t in FIGURES if (ROOT / rel).exists()]
    if not figures:
        note("results/ klasöründe grafik yok; önce deneyleri çalıştır.", "warn")
        return
    for row in range(0, len(figures), 2):
        cols = st.columns(2, gap="medium")
        for col, (path, kicker, title) in zip(cols, figures[row : row + 2], strict=False):
            with col, st.container(key=f"fig_{path.stem}"):
                html_block(f'<div class="qx-fig-k">{kicker}</div>'
                           f'<div class="qx-fig-t">{title}</div>')  # fmt: skip
                st.image(str(path), width="stretch")


def main() -> None:
    st.set_page_config(page_title="QFS-SDP · Kuantum özellik seçimi", page_icon="⚛",
                       layout="wide")  # fmt: skip
    st.markdown(f"<style>{STYLE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    head = st.empty()
    shown = st.session_state.get("qfs_result")
    masthead(head)
    t1, t2, t3 = st.tabs(["Kod kalitesi ölçümü", "Kuantum özellik seçimi", "Deney sonuçları"])
    with t1:
        code_quality_tab()
    with t2:
        qfs_tab()
    with t3:
        report_tab()
    if st.session_state.get("qfs_result") is not shown:  # a new QUBO solution in this run
        masthead(head)
    html_block('<div class="qx-foot"><span>Uygulama bu bilgisayarda çalışır; kod ve veri dışarı '
               "gönderilmez.</span><span>QFS-SDP</span></div>")  # fmt: skip


main()
