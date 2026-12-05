$env:MINIMAX_API_KEY = [Environment]::GetEnvironmentVariable('MINIMAX_API_KEY', 'User')
$env:AUTHORTOOL_PASSWORD = [Environment]::GetEnvironmentVariable('AUTHORTOOL_PASSWORD', 'User')
if (-not $env:AUTHORTOOL_DB) { $env:AUTHORTOOL_DB = Join-Path $PSScriptRoot 'data\library.sqlite3' }
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:PYTHONIOENCODING = 'utf-8'
$python = if ($env:AUTHORTOOL_PYTHON) { $env:AUTHORTOOL_PYTHON } elseif (Test-Path 'C:\Python313\python.exe') { 'C:\Python313\python.exe' } else { 'python' }
& $python -m uvicorn authortool.api:app --host 127.0.0.1 --port 8100
