@echo off
rem QFS-SDP uygulamasini baslatir: cift tikla, tarayicida http://localhost:8501 acilir.
cd /d "%~dp0"
rem Ilk calistirmada sanal ortam (.venv) yoksa kurulur: Python 3.11 ve internet gerekir.
if exist ".venv\Scripts\python.exe" goto calistir
echo Ilk calistirma: sanal ortam kuruluyor. Internet gerekir, 5-15 dakika surebilir.
py -3.11 -m venv .venv
if errorlevel 1 goto python_yok
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto kurulum_hatasi
echo Kurulum tamamlandi.
:calistir
rem Onceden acik kalmis bir QFS-SDP uygulamasi varsa kapat (yoksa eski kod calismaya devam eder).
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*streamlit*streamlit_app.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
rem PYTHONPATH=src: src altindaki kod degisince uygulama onu yeniden yukler.
set "PYTHONPATH=%~dp0src"
start "" http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
echo.
echo Uygulama kapandi. Bir hata mesaji varsa yukarida gorunur.
pause
exit /b 0
:python_yok
if exist ".venv" rmdir /s /q ".venv"
echo.
echo Python 3.11 bulunamadi. https://www.python.org/downloads/ adresinden Python 3.11 kurun
echo ("py launcher" secenegi isaretli olsun), sonra bu dosyaya yeniden cift tiklayin.
pause
exit /b 1
:kurulum_hatasi
if exist ".venv" rmdir /s /q ".venv"
echo.
echo Paketler kurulamadi. Internet baglantisini kontrol edip bu dosyaya yeniden cift tiklayin.
pause
exit /b 1
