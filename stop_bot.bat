@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "SILENT_MODE=0"
if /i "%~1"=="--silent" set "SILENT_MODE=1"
if /i "%~1"=="--no-pause" set "SILENT_MODE=1"

title Stop MAX Moderation Bot

set "BOT_ROOT=%~dp0"
if "%BOT_ROOT:~-1%"=="\" set "BOT_ROOT=%BOT_ROOT:~0,-1%"

echo [INFO] Stopping MAX Moderation Bot...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'SilentlyContinue';" ^
  "$root = $env:BOT_ROOT.ToLowerInvariant();" ^
  "$venvPrefix = ($env:BOT_ROOT + '\.venv\').ToLowerInvariant();" ^
  "$stopped = 0;" ^
  "$taskName = 'MaxModerationBot_Autostart';" ^
  "$task = Get-ScheduledTask -TaskName $taskName;" ^
  "if ($task -and $task.State -eq 'Running') {" ^
  "  Stop-ScheduledTask -TaskName $taskName;" ^
  "  Write-Output ('[OK] Stopped scheduled task: ' + $taskName);" ^
  "  $stopped++;" ^
  "}" ^
  "$wrappers = Get-CimInstance Win32_Process | Where-Object {" ^
  "  $cl = [string]$_.CommandLine; $clLow = $cl.ToLowerInvariant();" ^
  "  ($_.Name -match '^(wscript|cscript)\.exe$' -and $clLow.Contains($root) -and $clLow.Contains('autostart_hidden.vbs')) -or" ^
  "  ($_.Name -ieq 'cmd.exe' -and $clLow.Contains($root) -and $clLow.Contains('start_bot.bat'))" ^
  "};" ^
  "foreach ($p in $wrappers) {" ^
  "  Stop-Process -Id $p.ProcessId -Force;" ^
  "  Write-Output ('[OK] Stopped wrapper ' + $p.Name + ' (PID ' + $p.ProcessId + ')');" ^
  "  $stopped++;" ^
  "}" ^
  "$pythons = Get-CimInstance Win32_Process | Where-Object {" ^
  "  $cl = [string]$_.CommandLine; $clLow = $cl.ToLowerInvariant();" ^
  "  $exe = [string]$_.ExecutablePath; $exeLow = $exe.ToLowerInvariant();" ^
  "  $_.Name -match '^pythonw?\.exe$' -and $clLow -match 'run_bot\.py' -and ($clLow.Contains($root) -or $exeLow.StartsWith($venvPrefix))" ^
  "};" ^
  "foreach ($p in $pythons) {" ^
  "  Stop-Process -Id $p.ProcessId -Force;" ^
  "  Write-Output ('[OK] Stopped bot process ' + $p.Name + ' (PID ' + $p.ProcessId + ')');" ^
  "  $stopped++;" ^
  "}" ^
  "Start-Sleep -Milliseconds 500;" ^
  "$left = Get-CimInstance Win32_Process | Where-Object {" ^
  "  $cl = [string]$_.CommandLine; $clLow = $cl.ToLowerInvariant();" ^
  "  $exe = [string]$_.ExecutablePath; $exeLow = $exe.ToLowerInvariant();" ^
  "  ($_.Name -match '^pythonw?\.exe$' -and $clLow -match 'run_bot\.py' -and ($clLow.Contains($root) -or $exeLow.StartsWith($venvPrefix))) -or" ^
  "  ($_.Name -ieq 'cmd.exe' -and $clLow.Contains($root) -and $clLow.Contains('start_bot.bat'))" ^
  "};" ^
  "if ($left) {" ^
  "  foreach ($p in $left) { Stop-Process -Id $p.ProcessId -Force; Write-Output ('[OK] Force-stopped remaining ' + $p.Name + ' (PID ' + $p.ProcessId + ')'); }" ^
  "}" ^
  "if ($stopped -eq 0 -and -not $left) {" ^
  "  Write-Output '[INFO] Bot is not running.';" ^
  "} else {" ^
  "  Write-Output '[OK] MAX Moderation Bot stopped.';" ^
  "}"

if "%SILENT_MODE%"=="0" pause
exit /b 0
