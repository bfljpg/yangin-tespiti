# Tek komutla kurulum:  .\kur.cmd            (otomatik GPU algılar)
#                       .\kur.cmd -Cihaz amd (nvidia | amd | cpu ile zorla)
#                       .\kur.cmd -DryRun    (hiçbir şey kurmadan ne yapılacağını yazar)
param(
    [ValidateSet("otomatik", "nvidia", "amd", "cpu")][string]$Cihaz = "otomatik",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# --- 1) Python bul (3.10-3.12 tercih; yoksa PATH'teki python)
$py = $null
foreach ($s in @("3.12", "3.11", "3.10")) {
    & py "-$s" --version 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $py = @("py", "-$s"); break }
}
if (-not $py) {
    if (Get-Command python -ErrorAction SilentlyContinue) { $py = @("python") }
    else { Write-Host "[HATA] Python bulunamadi. python.org'dan 3.12 kurun ('Add to PATH' secili olsun)."; exit 1 }
}
Write-Host "[BILGI] Python: $($py -join ' ')"

# --- 2) GPU algila
$kartlar = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
Write-Host "[BILGI] Ekran kartlari: $($kartlar -join ' | ')"
if ($Cihaz -eq "otomatik") {
    if ($kartlar -match "NVIDIA")                  { $Cihaz = "nvidia" }   # NVIDIA varsa iGPU'ya bakilmaz
    elseif ($kartlar -match "AMD|Radeon|Intel")    { $Cihaz = "amd" }      # DirectML hepsini kapsar
    else                                           { $Cihaz = "cpu" }
}
Write-Host "[BILGI] Secilen kurulum: $Cihaz"

# --- 3) Komutlar
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$komutlar = @()
if (-not (Test-Path $venvPy)) { $komutlar += ,($py + @("-m", "venv", ".venv")) }
$komutlar += ,(@($venvPy, "-m", "pip", "install", "--upgrade", "pip"))
if ($Cihaz -eq "nvidia") {
    # CUDA'li torch ayri indeksten; ultralytics sonra gelir ki CPU torch'a dusmesin
    $komutlar += ,(@($venvPy, "-m", "pip", "install", "torch", "torchvision",
                     "--index-url", "https://download.pytorch.org/whl/cu126"))
}
$komutlar += ,(@($venvPy, "-m", "pip", "install", "-r", "requirements-$Cihaz.txt"))
$komutlar += ,(@($venvPy, "src\detect.py", "--cihaz-bilgi"))

foreach ($k in $komutlar) {
    Write-Host ">> $($k -join ' ')"
    if ($DryRun) { continue }
    & $k[0] $k[1..($k.Count - 1)]
    if ($LASTEXITCODE -ne 0) { Write-Host "[HATA] Komut basarisiz (kod $LASTEXITCODE)."; exit 1 }
}
if ($DryRun) { Write-Host "[BILGI] DryRun: hicbir sey kurulmadi."; exit 0 }
Write-Host "`n[TAMAM] Kurulum bitti. Calistirmak icin:  .\calistir.cmd --kamera-listele"
