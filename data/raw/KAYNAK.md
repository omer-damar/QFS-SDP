# Ham veri kaynakları

Dosyalar `src/qfs_sdp/data.py` içindeki SHA-256 değerleriyle doğrulanır.
Silinirse `python -c "from qfs_sdp.data import download_raw; download_raw('data/raw','promise'); download_raw('data/raw','mdp_clean_d2')"` ile yeniden indirilir.

## promise/ — orijinal PROMISE (Hat A, replikasyon)
- Kaynak: http://promise.site.uottawa.ca/SERepository/datasets/ (Borandağ ve ark. 2019, kaynak [27])
- 21 metrik + `defects` (true/false). Satır/sınıf sayıları makalenin Tablo 1'i ile birebir aynı.
- JM1'de 25 eksik değer var (pipeline içinde ortalama ile doldurulur, Weka `ReplaceMissingValues` gibi).
- Tekrarlı satırlar içerir (CM1 56, JM1 1973, KC1 897, PC1 155). Replikasyon için olduğu gibi bırakıldı.

## mdp_clean_d2/ — NASA MDP, Shepperd ve ark. (2013) temizliği, D'' sürümü (Hat B)
- Kaynak: https://github.com/klainfo/NASADefectDataset (Shepperd ve ark. verisinin yedeği,
  C. Tantithamthavorn), `CleanedData/MDP/D''/`
- Shepperd, M., Song, Q., Sun, Z., Mair, C. (2013). Data Quality: Some Comments on the NASA
  Software Defect Datasets. IEEE TSE 39(9):1208–1215. doi:10.1109/TSE.2013.11
- Eksik ve tekrarlı satır yok. CM1 ve PC1'de 37, JM1 ve KC1'de 21 metrik var. Etiket `Y`/`N`.

| Veri | PROMISE satır (hatalı) | D'' satır (hatalı) | D'' metrik |
|---|---|---|---|
| CM1 | 498 (49) | 327 (42) | 37 |
| JM1 | 10885 (2106) | 7720 (1612) | 21 |
| KC1 | 2109 (326) | 1162 (294) | 21 |
| PC1 | 1109 (77) | 679 (55) | 37 |
