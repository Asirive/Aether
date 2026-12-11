# Creates the Windows scheduled task that resumes the ablation queue every night at 12:00 am.
# Running this script is what creates the task; nothing else in the repo does.
#
#   Remove it:    Unregister-ScheduledTask -TaskName "Aether nightly ablation" -Confirm:$false
#   Stop a run:   Stop-ScheduledTask -TaskName "Aether nightly ablation"   (or close its window)
#   Progress:     Get-Content v2_ablation\runs\nightly.log -Tail 20
param(
    [string]$At = "00:00",
    [double]$Hours = 8
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "missing $python" }

$action = New-ScheduledTaskAction -Execute $python `
    -Argument "-u `"$PSScriptRoot\runner.py`" --hours $Hours" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Daily -At $At
# WakeToRun wakes a sleeping PC. No StartWhenAvailable: a missed midnight must not start
# training in the middle of the day. The time limit is a backstop; the runner pauses itself.
$settings = New-ScheduledTaskSettingsSet -WakeToRun -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours ([math]::Ceiling($Hours) + 1))
# Runs only while you are signed in (locked is fine); needs no password and no admin rights.
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive

Register-ScheduledTask -TaskName "Aether nightly ablation" -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Description "Resumes v2_ablation/runner.py"
