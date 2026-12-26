# Üçüncü taraf kaynak kodu (çapraz kontrol için)

Bu dosyalar GitHub'a konmaz (`.gitignore`). `python experiments/crosscheck_native.py` eksikse indirir ve
`src/qfs_sdp/native.py` içindeki SHA-256 değerleriyle doğrular. Yalnızca ölçüm aracımızı bağımsız
kodla sınamak için kullanılır; deney hattının parçası değildir.

| Dosya | Kaynak | Lisans | Kullanım |
|---|---|---|---|
| `cjson/cJSON.c`, `cJSON.h`, `LICENSE` | https://github.com/DaveGamble/cJSON, sürüm 1.7.19 | MIT | C: derlenip `tests/native/cjson_check.c` ile çalıştırılır; McCabe GCC'nin kontrol akış grafiğiyle karşılaştırılır |
| `commons-lang3/commons-lang3-3.17.0-sources.jar` | Maven Central, org.apache.commons:commons-lang3:3.17.0 (SHA-1 Maven Central ile aynı) | Apache 2.0 | Java: McCabe PMD 7.30 ile karşılaştırılır (`src/` altına açılır) |
