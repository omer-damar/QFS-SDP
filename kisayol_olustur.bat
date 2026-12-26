@echo off
rem Masaustune simgeli bir QFS-SDP kisayolu olusturur (uygulama.bat dosyasini acar).
setlocal
set "QFS_DIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $d=$env:QFS_DIR; $p=Join-Path ([Environment]::GetFolderPath('Desktop')) 'QFS-SDP.lnk'; $s=(New-Object -ComObject WScript.Shell).CreateShortcut($p); $s.TargetPath=Join-Path $d 'uygulama.bat'; $s.WorkingDirectory=$d; $s.IconLocation=(Join-Path $d 'docs\gorseller\qfs-sdp.ico')+',0'; $s.WindowStyle=1; $s.Description='QFS-SDP uygulamasini baslatir'; $s.Save()"
if errorlevel 1 goto hata
echo Masaustune QFS-SDP kisayolu eklendi. Bu klasoru tasirsan dosyayi yeniden calistir.
pause
exit /b 0
:hata
echo Kisayol olusturulamadi. Uygulamayi uygulama.bat ile acabilirsin.
pause
exit /b 1
