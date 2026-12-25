$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

python scripts/build_win32.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& "C:\Program Files\LLVM\bin\clang.exe" -O2 -Iwin32 win32\neon3d_win32.c win32\syscall_tramp.S `
  -o build\neon3d_win64.exe -Xlinker "/STACK:4194304,4194304" `
  -lkernel32 -luser32 -lgdi32 -ldwmapi -lsynchronization -lwinmm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built build\neon3d_win64.exe successfully."
