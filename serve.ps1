$env:MINIMAX_API_KEY = [Environment]::GetEnvironmentVariable('MINIMAX_API_KEY', 'User')
$env:AUTHORTOOL_PASSWORD = [Environment]::GetEnvironmentVariable('AUTHORTOOL_PASSWORD', 'User')
foreach ($name in 'ANTHROPIC_API_KEY', 'OPENAI_API_KEY', 'WRITER_OPENAI_MODEL', 'WRITER_CLAUDE_MODEL', 'WRITER_MINIMAX_MODEL') {
  $value = [Environment]::GetEnvironmentVariable($name, 'User')
  if ($value) { Set-Item -Path "env:$name" -Value $value }
}
if (-not $env:AUTHORTOOL_DB) { $env:AUTHORTOOL_DB = Join-Path $PSScriptRoot 'data\library_full.sqlite3' }
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:PYTHONIOENCODING = 'utf-8'
$python = if ($env:AUTHORTOOL_PYTHON) { $env:AUTHORTOOL_PYTHON } elseif (Test-Path 'C:\Python313\python.exe') { 'C:\Python313\python.exe' } else { 'python' }
& $python -m uvicorn authortool.api:app --host 127.0.0.1 --port 8100
