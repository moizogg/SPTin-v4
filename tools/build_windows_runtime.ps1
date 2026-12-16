# Builds ThirdParty\ClassifierV4\Runtime-v1 : a private embeddable Python 3.11.9 with the pinned packages,
# plus the worker code. Run from the repository root in PowerShell (needs internet once):
#   powershell -ExecutionPolicy Bypass -File tools\build_windows_runtime.ps1 -Out C:\build\ClassifierV4
param([string]$Out = "$PWD\build\ClassifierV4")
$ErrorActionPreference = "Stop"
$py = "3.11.9"
$rt = Join-Path $Out "Runtime-v1"
$worker = Join-Path $Out "Worker"
New-Item -ItemType Directory -Force -Path $rt, $worker | Out-Null
$zip = Join-Path $env:TEMP "python-$py-embed-amd64.zip"
Invoke-WebRequest "https://www.python.org/ftp/python/$py/python-$py-embed-amd64.zip" -OutFile $zip
Expand-Archive $zip -DestinationPath $rt -Force
# enable site-packages in the embeddable interpreter
$pth = Get-ChildItem $rt -Filter "python*._pth" | Select-Object -First 1
(Get-Content $pth.FullName) -replace '^#\s*import site', 'import site' | Set-Content $pth.FullName
Add-Content $pth.FullName "Lib\site-packages"
Invoke-WebRequest "https://bootstrap.pypa.io/get-pip.py" -OutFile (Join-Path $rt "get-pip.py")
& "$rt\python.exe" "$rt\get-pip.py" --no-warn-script-location
& "$rt\python.exe" -m pip install --no-warn-script-location --only-binary=:all: -r requirements-windows.txt
& "$rt\python.exe" -m pip freeze > (Join-Path $Out "lock.txt")
Remove-Item (Join-Path $rt "get-pip.py")
# worker code (no tests, notebooks or data)
foreach ($d in @("sptin_v4", "src", "tools")) { Copy-Item -Recurse -Force $d (Join-Path $worker $d) }
Get-ChildItem $worker -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
git rev-parse --short HEAD > (Join-Path $Out "VERSION.txt")
Write-Output "Built $Out  (runtime: $rt, worker: $worker\tools\viewer_worker.py)"
