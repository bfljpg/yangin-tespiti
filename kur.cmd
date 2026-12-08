@echo off
rem Bu cagri icin PowerShell betik ilkesini gecici asar (kalici ayar degismez).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kur.ps1" %*
