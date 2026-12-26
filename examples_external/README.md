# Dış kod örnekleri: bağımsız araçlarla doğrulanmış gerçek kod

Bu klasördeki iki dosya bizim yazmadığımız, yaygın kullanılan açık kaynak kodlardır. Uygulamanın
**Kod kalitesi ölçümü** sekmesinde ölçülüp **Derle ve karşılaştır** ile bağımsız araçlarla
karşılaştırılmak için seçildi. Dosyalar hiç değiştirilmeden alındı; SHA-256 değerleri aşağıda.

| Dosya | Kaynak | Sürüm | Lisans |
|---|---|---|---|
| `c/cJSON.c`, `c/cJSON.h` | https://github.com/DaveGamble/cJSON | 1.7.19 | MIT (`c/LICENSE`) |
| `java/CharRange.java` | Apache Commons Lang, Maven Central `org.apache.commons:commons-lang3:3.17.0` sources jar | 3.17.0 | Apache 2.0 (`java/LICENSE.txt`, `java/NOTICE.txt`) |

## Kullanım

1. Uygulamada **Kod kalitesi ölçümü** → **Hazır örnekler** → **Açık kaynak C ve Java: cJSON + Apache
   Commons Lang** → **Ölç**.
2. Aşağıda **Derle ve karşılaştır** (yaklaşık 15–20 saniye; GCC, JDK ve PMD gerekir).
3. Çıkan sayıları aşağıdaki "Beklenen sonuç" tablosuyla karşılaştır.

C ölçümü GCC'nin derlerken kurduğu kontrol akış grafiğiyle, Java ölçümü PMD ile karşılaştırılır.

## Beklenen sonuç

14 Aralık 2026'da uygulamada canlı çalıştırıldı ve `results/crosscheck/` içindeki kayıtlı sonuçlarla
birebir aynı çıktı.

| Ölçü | Beklenen |
|---|---|
| Ölçülen dosya / fonksiyon | 2 / 135 (cJSON 116, CharRange 19) |
| Derleme (gcc `-Wall -Wextra`, javac `-Xlint:all`) | 2/2 hatasız, 0 uyarı |
| C: bizim McCabe = GCC kontrol akış grafiği | **101/113 (%89)** |
| C: yalnızca bir tarafta görülen fonksiyon | 4 (karşılaştırmaya girmez) |
| Java: bizim McCabe = PMD | 14/19 (%74) |
| Java: PMD'nin iki tanım farkı düzeltilince | **19/19 (%100)** |

Fonksiyon fonksiyon beklenen değerler `kanit_beklenen_degerler.csv` dosyasındadır: her satırda bizim
ölçümümüz, bağımsız aracın değeri ve sonuç ("aynı", "farklı", "tanım farkı") yer alır. Uygulamadaki
**Tüm karşılaştırma** tablosu ve **Karşılaştırmayı CSV olarak indir** düğmesi aynı bilgiyi verir.

### Farklı çıkanlar neden farklı?

- **Java, 5 metot:** PMD iki noktada farklı sayar: her `throw` için +1 ekler, koşul dışındaki `&&` ve
  `||` işleçlerini saymaz. Bu iki kural bizim ölçümümüze uygulanınca 19 metodun 19'u aynı çıkar.
- **C, 12 fonksiyon:** Uygulama her fark için kaynak koddan okunan olası nedeni gösterir. Başlıcaları:
  içinde `&&`/`||` bulunan makrolar (biz kaynağı, GCC makro açıldıktan sonraki kodu sayar),
  `#if`/`#ifdef` blokları ve GCC'nin birleştirdiği `case` etiketleri. cJSON'un küçük harfli makroları
  (`can_access_at_index`, `cannot_access_at_index`, `can_read`) içlerinde birer `&&` taşır; her kullanım
  GCC'de +1 eder. `parse_object`, `parse_value`, `parse_array`, `buffer_skip_whitespace` ve
  `skip_utf8_bom`'da farkın tamamı budur (ör. `parse_object`: 7 kullanım, 20 → 27); uygulama bu
  hesabı "farkın tamamı bu" diye gösterir.
- **C, 4 fonksiyon yalnızca bir tarafta:** `internal_malloc`, `internal_free` ve `internal_realloc`
  yalnızca bizde görünür, çünkü `#if defined(_MSC_VER)` bloğunun içindedirler ve yalnızca Microsoft
  derleyicisinde derlenirler; GCC'de bunların yerine makro kullanılır. `strtod` ise yalnızca GCC'de
  görünür: cJSON'da tanımlı değildir, GCC'nin derlediği sistem başlık dosyasından gelir.

Commons Lang'in tamamında (4 060 metot) aynı karşılaştırma, iki tanım farkı düzeltilince %99.1 aynı
sonucu verir (`results/crosscheck/summary.csv`).

## Dosyaların değişmediğinin kanıtı (SHA-256)

| Dosya | SHA-256 |
|---|---|
| `c/cJSON.c` | `298581a04a36c0165da4b0aade235c23088cb2faa58651d720ea2f3706ed0b0d` |
| `c/cJSON.h` | `25b0145150d500498e4d209cec69c18c42cf818bffcc54690be3b895a2a16dee` |
| `c/LICENSE` | `a36dda207c36db5818729c54e7ad4e8b0c6fba847491ba64f372c1a2037b6d5c` |
| `java/CharRange.java` | `a09e877843e722f176180cb030183fbb20729bc178d9685150230abedf62c22b` |

cJSON değerleri `src/qfs_sdp/native.py` içinde kayıtlı olanlarla aynıdır. `CharRange.java`, SHA-256'sı
`5fdcac21…6b18` olan Maven Central sources jar'ından çıkarıldı ve jar içindeki dosyayla bayt bayt aynıdır.
Windows'ta doğrulamak için: `certutil -hashfile c\cJSON.c SHA256`.
