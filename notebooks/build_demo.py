"""Build notebooks/demo.ipynb (presentation demo). Run: python notebooks/build_demo.py

The notebook is generated from this script so that its cells stay reviewable in git.
Execute it with:  jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# QFS-SDP Gösterimi: Kuantum Özellik Seçimi ile Yazılım Hata Tahmini

Bu not defteri projenin tek bir veri seti üzerindeki akışını adım adım gösterir:

1. Veri setini seç ve incele
2. Metriklerin **önemini** (I) ve **birbirini tekrarını** (R) hesapla
3. QUBO problemini kur, **α**'yı ayarla ve çözücüyle (**SA** veya **QAOA**) çöz
4. Seçilen metriklerle modeli eğit, **tüm metriklerle** karşılaştır
5. **En riskli modülleri** listele
6. Aynı ölçüm ve risk tahminini **bu projenin kendi koduna** uygula (radon)

> Not: Burada gösterim için tek bir eğitim/test bölmesi (%70/%30) kullanılıyor. Ana
> sonuçlar 5×2 tabakalı çapraz doğrulamayla elde edildi (`results/` klasörü).
"""),
    md("## 0. Ayarlar\nBu hücredeki değerleri değiştirip tüm hücreleri yeniden çalıştırabilirsin."),
    code("""DATASET = "CM1"              # CM1, KC1, PC1, JM1
VERSION = "mdp_clean_d2"     # "mdp_clean_d2" (temiz) veya "promise" (orijinal)
K = 4                        # seçilecek metrik sayısı (ALPHA verilirse yok sayılır)
ALPHA = None                 # örn. 0.98; None -> K metrik seçtiren α ikili aramayla bulunur
SOLVER = "simulated_annealing"   # "simulated_annealing" veya "qaoa"
QAOA_QUBITS = 10             # QAOA için: en önemli bu kadar metrikle sınırla (kubit sayısı)
QAOA_REPS = 2                # QAOA devre derinliği p
CLASSIFIER = "logistic_regression"   # "logistic_regression", "random_forest", "naive_bayes"
SEED = 42"""),
    code("""import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.model_selection import train_test_split

from qfs_sdp.data import load_dataset
from qfs_sdp.evaluate import compute_metrics
from qfs_sdp.models import build_pipeline, make_classifier
from qfs_sdp.qubo import energy, importance_vector, qubo_matrix, redundancy_matrix
from qfs_sdp.solvers import brute_force, find_alpha_for_k, qaoa, simulated_annealing

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
pd.set_option("display.width", 140)
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.spines.top": False, "axes.spines.right": False})"""),
    md("## 1. Veri"),
    code("""X, y = load_dataset(DATASET, VERSION, ROOT / "data" / "raw")
X = X.fillna(X.mean())
print(f"{DATASET} ({VERSION}): {len(y)} modül, {X.shape[1]} metrik, "
      f"hatalı oranı %{100 * y.mean():.1f}")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
print(f"eğitim: {len(y_tr)} modül, test: {len(y_te)} modül")
X.head()"""),
    md("""## 2. Önem (I) ve tekrar (R)

- **I_i** = metrik ile "hatalı mı?" etiketi arasındaki **karşılıklı bilgi** (yüksek = önemli)
- **R_ij** = iki metrik arasındaki karşılıklı bilgi (yüksek = birbirinin tekrarı)

Ikisi de **yalnızca eğitim verisinden** hesaplanır (veri sızıntısı yok)."""),
    code("""I = importance_vector(X_tr.to_numpy(), y_tr)
cols = np.array(X.columns)
if SOLVER == "qaoa":                      # kubit sınırı: en önemli QAOA_QUBITS metrik
    keep = np.argsort(-I, kind="stable")[:QAOA_QUBITS]
else:
    keep = np.arange(len(cols))
names, imp = cols[keep], I[keep]
R = redundancy_matrix(X_tr.to_numpy()[:, keep])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
order = np.argsort(imp)
axes[0].barh(names[order], imp[order], color="#2a78d6")
axes[0].set_title("Önem: I_i = MI(metrik; etiket)", loc="left")
axes[0].tick_params(labelsize=7)
im = axes[1].imshow(R, cmap="Blues")
axes[1].set_title("Tekrar: R_ij = MI(metrik_i; metrik_j)", loc="left")
axes[1].set_xticks(range(len(names)), names, rotation=90, fontsize=6)
axes[1].set_yticks(range(len(names)), names, fontsize=6)
fig.colorbar(im, ax=axes[1], shrink=0.8)
plt.tight_layout(); plt.show()
n = len(names)
print(f"Problem boyutu: {n} metrik -> 2^{n} = {2 ** n:,} olası seçim")"""),
    md("""## 3. QUBO, α ve çözüm

Enerji fonksiyonu (Mücke ve ark. 2023):

$$Q(x,\\alpha) = -\\alpha \\sum_i I_i x_i + (1-\\alpha) \\sum_{i,j} R_{ij} x_i x_j$$

- α büyüdükçe "önem" ağır basar ve daha çok metrik seçilir.
- α verilmezse, tam **K** metrik seçtiren α **ikili aramayla** bulunur."""),
    code("""if ALPHA is None:
    method = "brute_force" if (SOLVER == "qaoa" and len(names) <= 22) else "simulated_annealing"
    search = find_alpha_for_k(imp, R, K, method=method, seed=SEED)
    alpha = search.alpha
    hist = pd.DataFrame(search.history, columns=["alpha", "seçilen metrik", "enerji"])
    print(f"İkili arama {len(hist)} adımda α* = {alpha:.5f} buldu:")
    display(hist.round(5))
else:
    alpha = ALPHA
Q = qubo_matrix(imp, R, alpha)

if SOLVER == "qaoa":
    sol = qaoa(Q, reps=QAOA_REPS, seed=SEED)
else:
    sol = simulated_annealing(Q, num_reads=100, seed=SEED)
selected = names[sol.x.astype(bool)]
print(f"Çözücü: {SOLVER}  |  α = {alpha:.5f}  |  enerji = {sol.energy:.5f}")
print("Seçilen metrikler:", ", ".join(selected))

if len(names) <= 22:
    bf = brute_force(Q)
    same = (bf.x == sol.x).all()
    print(f"Kesin çözüm (brute force) enerjisi = {bf.energy:.5f} -> "
          f"{'çözücü kesin optimumu buldu ✔' if same else 'çözücü optimumdan farklı ✘'}")
    if SOLVER == "qaoa":
        p = sol.probability_of(bf.x)
        print(f"QAOA'da optimumun tek ölçümde gelme olasılığı: %{100 * p:.2f} "
              f"(rastgele tahmin: %{100 / 2 ** len(names):.2f})")"""),
    md("""## 4. Model: seçilen metrikler ve tüm metrikler

Aynı sınıflandırıcı iki kez eğitilir: yalnızca seçilen metriklerle ve tüm metriklerle.
Ölçekleme ve SMOTE yalnızca eğitim verisine uygulanır."""),
    code("""def evaluate(columns):
    pipe = build_pipeline(make_classifier(CLASSIFIER, SEED), seed=SEED)
    pipe.fit(X_tr[columns], y_tr)
    proba = pipe.predict_proba(X_te[columns])[:, 1]
    return pipe, proba, compute_metrics(y_te, (proba >= 0.5).astype(int), proba)

pipe_sel, proba_sel, m_sel = evaluate(list(selected))
_, _, m_all = evaluate(list(X.columns))
res = pd.DataFrame({f"QFS ({len(selected)} metrik)": m_sel,
                    f"Tüm metrikler ({X.shape[1]})": m_all}).T
res = res[["auc", "mcc", "pd", "pf", "gm"]].round(3)
res.columns = ["AUC", "MCC", "pd (yakalama)", "pf (yanlış alarm)", "GM"]
res"""),
    md("""## 5. En riskli modüller

Test setindeki modüller, modelin "hatalı" olasılığına göre sıralanır. Test eforu önce bu
modüllere yönlendirilebilir."""),
    code("""risk = X_te[list(selected)].copy()
risk.insert(0, "hata olasılığı", proba_sel.round(3))
risk.insert(1, "gerçekte hatalı mı?", np.where(y_te == 1, "EVET", "hayır"))
top = risk.sort_values("hata olasılığı", ascending=False).head(10)
hit = (top["gerçekte hatalı mı?"] == "EVET").sum()
print(f"En riskli 10 modülden {hit} tanesi gerçekten hatalı "
      f"(test setinde genel hatalı oranı %{100 * y_te.mean():.0f}).")
top"""),
    md("""## 6. Kendi kodumuz: ölçüm aracı ve hata riski

Aynı ölçüleri (satır sayıları, McCabe karmaşıklığı, Halstead) bu projenin kendi Python kodu için
**radon** ölçüm aracıyla hesaplıyoruz. Ardından 4 NASA projesiyle eğitilen bir model,
fonksiyonlarımızı hata riskine göre sıralıyor.

> Dikkat: Model NASA'nın C/C++ kodlarından öğrendi. Bizim Python kodumuz için sonuç kesin bir hata
> tahmini değil, **"dikkat edilmesi gereken fonksiyonlar"** listesi olarak okunmalı. Model yalnızca
> iki dilde aynı anlama gelen boyut ve karmaşıklık ölçülerini kullanıyor."""),
    code("""from qfs_sdp.code_metrics import (cross_project_auc, file_maintainability, measure_tree,
                                 nasa_training_data, score_functions)

paths = [ROOT / "src" / "qfs_sdp", ROOT / "experiments", ROOT / "app"]
funcs = measure_tree(paths, root=ROOT)
nasa = nasa_training_data(ROOT / "data" / "raw")
auc = cross_project_auc(nasa, SEED)
print(f"Ölçülen: {funcs.file.nunique()} dosya, {len(funcs)} fonksiyon")
print("McCabe derecesi (A en iyi):", funcs.cc_rank.value_counts().sort_index().to_dict())
ours = f"{funcs['loc'].median():.0f} / {funcs['v(g)'].median():.0f}"
theirs = f"{nasa['loc'].median():.0f} / {nasa['v(g)'].median():.0f}"
print(f"Ortanca satır / karmaşıklık: bizim {ours}, NASA {theirs}")
print(f"Model, görmediği NASA projelerinde AUC {auc.auc.min():.2f}–{auc.auc.max():.2f} veriyor.")
risk = score_functions(funcs, nasa, SEED)
risk[["file", "function", "line", "loc", "v(g)", "cc_rank", "risk"]].head(10).round(2)"""),
    md("""## 7. Raporun ana grafikleri (5×2 CV, `results/`)

Tüm deneyler `python experiments/run_all.py --config config.yaml` ile yeniden üretilir."""),
    code("""for path, title in [
    ("results/stats/cd_auc.png", "AS1: yöntemlerin ortalama sırası (AUC)"),
    ("results/selection/frequency_heatmap.png", "AS3: en sık seçilen metrikler"),
    ("results/sweep/k_vs_auc.png", "Metrik sayısı – AUC"),
    ("results/solvers/qaoa_quality.png", "AS2: QAOA çözüm kalitesi"),
    ("results/qml/vqc_vs_classical.png", "AS4: kuantum sınıflandırıcı (VQC)"),
    ("results/replication/paper_vs_ours.png", "Borandağ ve ark. (2019) replikasyonu"),
    ("results/own_code/own_code_quality.png", "Kendi kodumuzun ölçümü ve hata riski"),
]:
    p = ROOT / path
    if p.exists():
        print(title)
        display(Image(filename=str(p), width=820))"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("demo.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
