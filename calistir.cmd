@echo off
rem Sanal ortami etkinlestirmeden detect.py calistirir. Ornek: calistir.cmd --kamera 1
"%~dp0.venv\Scripts\python.exe" "%~dp0src\detect.py" %*
