<div align="center">

# QFS-SDP

### Yazılım hata tahmininde kuantum özellik seçimi

Kodu ölçen, hataya en yatkın fonksiyonları sıralayan ve hangi metriklerin gerçekten gerekli olduğunu<br>
kuantum bilgisayarlara uygun bir optimizasyon problemi olarak çözen bir araç.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-QAOA-6929C4?logo=qiskit&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-VQC-0F766E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-uygulama-FF4B4B?logo=streamlit&logoColor=white)
![Testler](https://img.shields.io/badge/pytest-114_test-2E7D32?logo=pytest&logoColor=white)

[Öne çıkanlar](#öne-çıkanlar) · [Uygulama](#uygulama) · [Yöntem](#yöntem) · [Sonuçlar](#sonuçlar) · [Kurulum](#kurulum) · [Doğrulama](#doğrulama)

![QFS-SDP uygulamasının açılış ekranı](docs/gorseller/kapak.png)

</div>

## Problem

Test ekibinin zamanı sınırlıdır ve bir projedeki bütün modüller aynı riski taşımaz. Yazılım hata tahmini,
kodu ölçen metriklere (satır sayısı, McCabe karmaşıklığı, Halstead ölçüleri) bakarak hangi modülün hatalı
olabileceğini önceden kestirir ve test emeğini doğru yere yönlendirir.

Sorun şu: bu metriklerin birçoğu birbirini tekrar eder. "En önemli 8 metriği al" diyen klasik bir yöntem,
aynı bilgiyi taşıyan 8 metriği seçebilir. Bu proje seçimi bir **enerji problemi** olarak kurar. Önemli bir
metriği seçmek enerjiyi düşürür, birbirinin kopyası iki metriği birlikte seçmek yükseltir. En düşük enerjili
seçim, hem önemli hem de birbirinden farklı metriklerden oluşur. Bu biçim (QUBO), QAOA gibi kuantum
algoritmalarının doğrudan çözebildiği biçimdir.

**Ana soru:** Kuantum özellik seçimi (QFS), çok daha az metrikle tahmin başarısını koruyabilir mi?

## Öne çıkanlar

- **29 yerine 8 metrikle aynı düzeyde başarı.** Dört NASA projesinde ortalama AUC 0.728; bütün metriklerle 0.727.
- **Gerçek kodda çalışan ölçüm aracı.** Python, C/C++ ve Java fonksiyonlarını ölçer, NASA verisiyle eğitilen
  modelle riske göre sıralar.
- **Bağımsız araçlarla sınanan ölçümler.** McCabe değerleri GCC'nin kontrol akış grafiği ve PMD ile
  karşılaştırılır; farkların olası nedeni kaynak koddan okunup yanına yazılır.
- **İki kuantum yöntemi.** Özellik seçimi için QAOA (Qiskit), sınıflandırma için 4 kubitlik varyasyonel devre (PennyLane).
- **Yayımlanmış bir çalışmanın yeniden üretimi.** Karşılaştırılan 252 değerin %91'i ±0.02 içinde.
- **Tek komutla tekrarlanabilir deneyler.** Sabit tohum, tek yapılandırma dosyası, veri sızıntısını denetleyen testler.

## Uygulama

`uygulama.bat` dosyasına çift tıklayınca tarayıcıda açılır. Kod ve veri bilgisayardan dışarı çıkmaz.

### 1. Kodu ölç, riskli fonksiyonları bul

Bir klasör, dosya ya da hazır örnek seçilir. Her fonksiyonun boyutu, karmaşıklığı ve Halstead ölçüleri
hesaplanır; model hata riskini tahmin eder. Aşağıda açık kaynak **cJSON** ve **Apache Commons Lang**
kütüphanelerinden 135 fonksiyon görülüyor. Sağ üstteki koyu noktalar hem uzun hem çok dallanan, yani önce
test edilmesi gereken fonksiyonlardır.

![Fonksiyonların boyut, karmaşıklık ve hata riski grafiği](docs/gorseller/risk_haritasi.png)

### 2. Metrikleri kuantum özellik seçimiyle seç

Solda her metriğin hatayla ilişkisi, sağda metriklerin birbirini ne kadar tekrar ettiği yer alır. Yeşil çubuklar
seçilen metriklerdir. `LOC_TOTAL` önemde üçüncü olduğu hâlde seçilmez, çünkü seçilen `NUM_UNIQUE_OPERANDS` ile
büyük ölçüde aynı bilgiyi taşır.

![Metriklerin önem grafiği ve tekrar ısı haritası](docs/gorseller/qfs_onem_tekrar.png)

Çözüm bir 0/1 dizisidir: her kare bir metrik, 1 olanlar seçilenler. Aynı ekranda seçilen metriklerle ve bütün
metriklerle eğitilen modeller karşılaştırılır.

![QUBO çözümü ve model karşılaştırması](docs/gorseller/qfs_cozum_model.png)

### 3. Ölçümü derleyiciyle doğrula

Kod GCC ve javac ile derlenir (çalıştırılmaz). Her fonksiyonun McCabe değeri bağımsız araçla karşılaştırılır.
Fark varsa olası nedeni yazılır: açılan makrolar, `#ifdef` blokları, birleşen `case` etiketleri.

<details>
<summary><b>Ekran görüntüsünü göster</b></summary>

<br>

![Derleyici ve bağımsız araç kontrolü](docs/gorseller/derleyici_kontrolu.png)

</details>

## Yöntem

```mermaid
flowchart TB
    A["<b>NASA verisi</b><br/>CM1, KC1, PC1, JM1"] --> B["<b>5×2 tabakalı çapraz doğrulama</b>"]
    B --> C
    subgraph T["Yalnızca eğitim katında öğrenilir"]
        C["<b>Ön işleme</b><br/>eksik değer, ölçekleme"] --> D["<b>Özellik seçimi</b><br/>QFS, MI, ReliefF, RFE, MVFS"]
        D --> E["<b>SMOTE ve sınıflandırıcı</b><br/>RF, LR, NB"]
    end
    E --> G["<b>Test katında ölçüm</b><br/>AUC, MCC, F1, GM"]
    G --> H["<b>İstatistik</b><br/>Friedman ve Nemenyi testleri"]
```

Özellik seçimi, Mücke ve arkadaşlarının (2023) QUBO formülüyle yapılır:

```math
Q(x,\alpha) = -\alpha \sum_i I_i x_i + (1-\alpha) \sum_{i,j} R_{ij} x_i x_j, \qquad x_i \in \{0,1\}
```

- **I<sub>i</sub> (önem):** metriğin hata etiketiyle paylaştığı bilgi.
- **R<sub>ij</sub> (tekrar):** iki metriğin birbiriyle paylaştığı bilgi.
- **α:** ikisi arasındaki denge. İstenen sayıda metrik seçilecek şekilde ikili aramayla bulunur.

| Çözücü | Araç | Görevi |
|---|---|---|
| Benzetilmiş tavlama | `dwave-neal` | Bütün deneylerin ana çözücüsü (klasik) |
| Kaba kuvvet | NumPy | Kesin optimumla doğrulama |
| QAOA | Qiskit Aer | 10–12 kubitte kavram kanıtı (kuantum simülatörü) |

## Sonuçlar

### QFS başarıyı koruyor mu?

Dört veri seti ve üç sınıflandırıcının (12 deney) ortalaması:

| Yöntem | Ortalama metrik sayısı | AUC | MCC | Ortalama sıra (AUC, 1 en iyi) |
|---|:---:|:---:|:---:|:---:|
| Tüm metrikler | 29 | 0.727 | 0.240 | 2.50 |
| **QFS** | **8** | **0.728** | **0.244** | **2.83** |
| Karşılıklı bilgi (MI) | 8 | 0.724 | 0.232 | 3.17 |
| MVFS | 5.2 | 0.718 | 0.228 | 3.67 |
| ReliefF | 8 | 0.718 | 0.227 | 4.08 |
| RFE | 8 | 0.714 | 0.224 | 4.75 |

QFS ile bütün metrikler arasında anlamlı fark bulunmadı (Nemenyi p = 0.998). QFS seçiciler arasında en iyi
ortalama sırayı aldı, ancak diğer seçicilerden üstünlüğü istatistiksel olarak gösterilemedi.

![Kritik fark diyagramı](results/stats/cd_auc.png)

### Kaç metrik yeterli?

![Metrik sayısı ve AUC ilişkisi](results/sweep/k_vs_auc.png)

### Kuantum algoritması ne kadar iyi?

Benzetilmiş tavlama, 21 metrikli 18 problemin 18'inde kesin optimumu buldu. QAOA, optimum çözümü rastgele
tahmine göre ortalama 8–40 kat daha olası hâle getirdi; simülatörde ise klasik çözücüden çok daha yavaş çalıştı.

![QAOA çözüm kalitesi](results/solvers/qaoa_quality.png)

### Kuantum sınıflandırıcı

QFS'nin seçtiği 4 metrik, 4 kubitlik varyasyonel kuantum sınıflandırıcıya (VQC) verildi. Aynı 4 metrikle
ortalama AUC: VQC 0.703, Random Forest 0.704, lojistik regresyon 0.717, Naive Bayes 0.692. Kuantum devre
klasik modellere yakın, onlardan üstün değil.

![VQC ve klasik modellerin karşılaştırması](results/qml/vqc_vs_classical.png)

### Hangi metrikler seçiliyor?

QFS seçimlerini farklı metrik ailelerine dağıtır (en büyük pay Halstead, %33). Yalnızca öneme bakan MI
ise seçimlerinin %60'ını Halstead ailesinden yapar.

<details>
<summary><b>Isı haritasını göster</b></summary>

<br>

![En sık seçilen metrikler](results/selection/frequency_heatmap.png)

</details>

## Kurulum

**Gereken:** Windows ve [Python 3.11](https://www.python.org/downloads/) (kurulumda "py launcher" işaretli olsun).

1. Depoyu indir: **Code → Download ZIP** ya da `git clone https://github.com/omer-damar/QFS-SDP.git`
2. `uygulama.bat` dosyasına çift tıkla. İlk açılışta gerekli paketleri kendisi kurar (internet gerekir, 5–15 dakika).
3. İstersen `kisayol_olustur.bat` dosyasına çift tıkla; masaüstüne simgeli bir **QFS-SDP** kısayolu ekler.

"Derle ve karşılaştır" bölümü için GCC, JDK ve PMD gerekir. Kurulu değillerse uygulamanın geri kalanı aynen çalışır.

<details>
<summary><b>Terminalden kurulum, deneyler ve testler</b></summary>

<br>

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .

# Bütün deneyler (yaklaşık 1,5 saat)
.venv\Scripts\python.exe experiments\run_all.py --config config.yaml

# Tek aşama: main, stats, replication, solvers, selection, sweep, qml
.venv\Scripts\python.exe experiments\run_all.py --config config.yaml --stages stats

# Kod ölçümü (uygulamasız)
.venv\Scripts\python.exe experiments\measure_code.py examples\c\qubo_solver.c

# Testler
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -m slow
```

</details>

Anlatımlı not defteri: [`notebooks/demo.ipynb`](notebooks/demo.ipynb)

## Doğrulama

| Soru | Kontrol | Sonuç |
|---|---|---|
| Veri sızıntısı var mı? | Etiketler karıştırılıp deney tekrarlandı | Yöntem ortalamaları AUC 0.48–0.51 (rastgele düzeyi) |
| Çözücü doğru mu? | Kaba kuvvetle kesin çözüm | 18 problemin 18'inde aynı |
| MVFS doğru uygulandı mı? | Weka 3.8.1 ile sıralama karşılaştırması | 16/16 aynı |
| Makale yeniden üretildi mi? | Borandağ ve ark. (2019), Tablo 4–7 | 252 değerin %91'i ±0.02 içinde |
| C ölçümü doğru mu? | cJSON, GCC kontrol akış grafiği | 113 fonksiyonun 101'i aynı (%89) |
| Java ölçümü doğru mu? | Apache Commons Lang, PMD | 4 060 metodun %90'ı, PMD'nin iki tanım farkı düzeltilince %99'u aynı |

### Sınırlar

- Kuantum algoritmaları simülatörde çalıştırıldı; gerçek kuantum donanımı kullanılmadı.
- QAOA, kubit sayısı nedeniyle 10–12 metriğe indirilmiş problemde denendi.
- VQC eğitimi, süre nedeniyle eğitim katı başına en çok 600 örnekle yapıldı.
- Risk modeli NASA projelerinden öğrendi. Başka projelerdeki sonuçlar, özellikle Python ve Java'da, kesin
  tahmin değil bir öncelik listesidir.

## Proje yapısı

```
app/                 Streamlit uygulaması ve arayüz stili
src/qfs_sdp/         Yöntemler: QUBO, çözücüler, MVFS, VQC, kod ölçümü, istatistik
experiments/         Deneyleri ve çapraz kontrolleri çalıştıran betikler
notebooks/           Anlatımlı gösterim not defteri
data/                NASA verisi (SHA-256 doğrulamalı) ve referans tablolar
results/             Otomatik üretilen CSV ve grafikler
examples/            Aynı QUBO çözücünün C ve Java sürümleri
examples_external/   Ölçüm aracını sınamak için açık kaynak kod
tests/               Otomatik testler
config.yaml          Bütün deney parametreleri
```

## Kaynaklar

- Mücke ve ark. (2023). Feature selection on quantum computers. *Quantum Machine Intelligence* 5:11. [doi](https://doi.org/10.1007/s42484-023-00099-z)
- Borandağ, Özçift, Kılınç, Yücalar (2019). Majority Vote Feature Selection Algorithm in Software Fault Prediction. *ComSIS* 16(2):515–539. [doi](https://doi.org/10.2298/CSIS180312039B)
- Acar, Yılmaz (2021). COVID-19 detection on IBM quantum computer with classical-quantum transfer learning. *Turk J Elec Eng & Comp Sci* 29(1):46–61. [doi](https://doi.org/10.3906/elk-2006-94)
- Shepperd, Song, Sun, Mair (2013). Data Quality: Some Comments on the NASA Software Defect Datasets. *IEEE TSE* 39(9):1208–1215. [doi](https://doi.org/10.1109/TSE.2013.11)
- Demšar (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *JMLR* 7:1–30.

Üçüncü taraf dosyaların kaynak ve lisansları: [`examples_external/README.md`](examples_external/README.md),
[`data/raw/KAYNAK.md`](data/raw/KAYNAK.md).
