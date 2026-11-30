# Frees the PC's memory before a run on a 32 GB PC: shows what holds RAM, closes the
# background apps you agree to, and checks the paging file. A run in the world holds
# about 33 GB of commit at its peak; with other apps open a 32 GB PC ran out (12 fps,
# blurry textures).
#   powershell -ExecutionPolicy Bypass -File scripts\lean-windows.ps1
#   -Yes          close the apps in -Close without asking
#   -Close        the process names offered for closing (defaults below)
param(
    [switch]$Yes,
    [string[]]$Close = @('chrome', 'msedge', 'firefox', 'Discord', 'steamwebhelper', 'steam', 'EpicGamesLauncher',
                        'ProtonVPN.Client', 'Spotify', 'OneDrive', 'Teams', 'ms-teams', 'PhoneExperienceHost', 'MuseHub')
)

function Show-Memory {
    $os = Get-CimInstance Win32_OperatingSystem
    $free = $os.FreePhysicalMemory / 1MB
    $limit = $os.TotalVirtualMemorySize / 1MB
    $used = ($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB
    '{0:N1} GB of RAM free of {1:N1}; commit {2:N1} GB used of a {3:N1} GB limit' -f $free, ($os.TotalVisibleMemorySize / 1MB), $used, $limit
    return $limit
}

Write-Host 'Before:'
$limit = Show-Memory | ForEach-Object { if ($_ -is [string]) { Write-Host "  $_" } else { $_ } }

Write-Host "`nLargest users of RAM:"
Get-Process | Group-Object ProcessName |
    ForEach-Object { [pscustomobject]@{ Name = $_.Name; GB = [math]::Round(($_.Group | Measure-Object WorkingSet64 -Sum).Sum / 1GB, 2) } } |
    Sort-Object GB -Descending | Select-Object -First 12 | ForEach-Object { Write-Host ('  {0,-28} {1,6:N2} GB' -f $_.Name, $_.GB) }

$running = Get-Process -Name $Close -ErrorAction SilentlyContinue | Group-Object ProcessName
if ($running) {
    $gb = ($running | ForEach-Object { $_.Group } | Measure-Object WorkingSet64 -Sum).Sum / 1GB
    Write-Host ("`nBackground apps open: {0} ({1:N1} GB)" -f (($running.Name) -join ', '), $gb)
    $go = $Yes -or ((Read-Host 'Close them? Unsaved work in them is lost. [y/N]') -match '^(y|yes)$')
    if ($go) {
        foreach ($g in $running) {
            foreach ($p in $g.Group) { $null = $p.CloseMainWindow() }
        }
        Start-Sleep -Seconds 3
        Get-Process -Name $Close -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Write-Host '  Closed.'
    }
}

Write-Host "`nAfter:"
$limit = Show-Memory | ForEach-Object { if ($_ -is [string]) { Write-Host "  $_" } else { $_ } }
if ($limit -lt 55) {
    Write-Host ("`nThe commit limit is {0:N1} GB: a run wants about 33 GB of it besides everything else." -f $limit)
    Write-Host '  Give the paging file a fixed size on an SSD (System Properties > Advanced > Performance'
    Write-Host '  Settings > Advanced > Virtual memory: C:, Custom size 24576 / 32768 MB) and restart.'
}
