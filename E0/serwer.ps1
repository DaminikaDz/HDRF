# Uruchamia polecenie jako zadanie Harmonogramu (przezywa zamkniecie SSH i Claude Code).
# Proces dziala pod usluga Harmonogramu, poza drzewem procesow sesji.
#
#   powershell -File E0\serwer.ps1 -Nazwa krok7 -Polecenie "E0\krok7_lhs.py --folds 5"
#   log: results\E0\serwer_<Nazwa>.log ; zadanie: hdrf_<Nazwa>
#
# Status/sprzatanie:
#   Get-ScheduledTask hdrf_* ; Get-Content results\E0\serwer_<Nazwa>.log -Tail 5
#   Unregister-ScheduledTask hdrf_<Nazwa> -Confirm:$false
param(
    [Parameter(Mandatory)][string]$Nazwa,
    [Parameter(Mandatory)][string]$Polecenie
)
$ErrorActionPreference = "Stop"
$HDRF = Split-Path $PSScriptRoot -Parent
$py = Join-Path $HDRF ".venv\Scripts\python.exe"
$log = Join-Path $HDRF "results\E0\serwer_$Nazwa.log"
$arg = "/c `"`"$py`" $Polecenie > `"$log`" 2>&1`""
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $arg -WorkingDirectory $HDRF
# Bez limitu czasu, bez zatrzymywania na baterii/bezczynnosci (dlugie eksperymenty).
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -DontStopOnIdleEnd -StartWhenAvailable
Register-ScheduledTask -TaskName "hdrf_$Nazwa" -Action $action -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName "hdrf_$Nazwa"
Write-Output "Uruchomiono hdrf_$Nazwa; log: $log"
