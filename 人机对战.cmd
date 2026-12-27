@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "try { $info = Invoke-RestMethod http://127.0.0.1:8799/decks -TimeoutSec 2; if ($info.decks.kaveh) {exit 0} } catch {} exit 1"
if not errorlevel 1 goto open
start "" /min ".venv\Scripts\python.exe" -m arena.play --port 8799
powershell.exe -NoProfile -Command "foreach ($i in 1..60) {try { $info = Invoke-RestMethod http://127.0.0.1:8799/decks -TimeoutSec 2; if ($info.decks.kaveh) {exit 0} } catch {} Start-Sleep -Seconds 1 } exit 1"
if errorlevel 1 (
 echo Unable to start arena.play. Check the checkpoint and port 8799.
 pause
 exit /b 1
)
:open
start "" http://127.0.0.1:8799/
