# Starts the title with the settings this fork is measured with (README.md, "How to test it with
# the frame rate we get").
#   scripts\play.ps1 -Exe <path of your own copy's executable> -Build release
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
#               (its shaders are another translation: run `victory shaders` without VICTORY_RT_MISS)
# -Build        target\release (what the README's benchmark is of) or target\diag (the default)
# -Console      series-s (the default: the profile for 8 GB cards) or series-x
# -LowVram      for 6 GB cards (RTX 2060, RTX 3060 Laptop, GTX 1660): 720p, no texture pool,
#               1 GB of title buffers on the card, textures one mip level down, 256 lists in
#               flight (the pause menu ran out of card memory at 1080p). Warm the pipelines first.
# -LowRam       for 16 GB PCs: smaller windows of title memory, no breadcrumbs (untested)
# -Rtx3080      for 10 GB cards (RTX 3080): the launcher's Series X profile (its switches are read
#               from scripts\launcher\options.json), composed at 2560x1440 with the scene at 0.75
#               (untested on a 3080; -More @{VICTORY_RENDER_SCALE='0.5'} if the card runs out)
# -InPlace      the card reads title memory in place, no PC copies (untested; try with -LowRam)
# -MouseKeyboard  mouse and keyboard drive the pad (WASD, the mouse for the camera); the keys are in
#               %LOCALAPPDATA%\victory\bindings.ini, copied from the repository's bindings.ini the first time
# -Fps          cap rendered frames at this rate. 60 and 120 are the usual ones; 0 is no cap.
#               Sets VICTORY_FRAME_INTERVAL_US and VICTORY_FRAME_TIMING=1 to adjust the
#               title's timers as well. Omitted, the title's interval stands.
# -More         other settings, or other values for these: -More @{VICTORY_THIN='0'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [switch]$LowVram,
    [switch]$LowRam,
    [switch]$InPlace,
    [switch]$Rtx3080,
    [switch]$MouseKeyboard,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [hashtable]$More = @{},
    [ValidateRange(0, 1000)][int]$Fps
)
$settings = @{
    # The base: the title's own upscaler, 1080p, and the pipelines a run draws with written down
    # (`victory warm --used` makes them ahead of the next run).
    VICTORY_UPSCALER = '6'; VICTORY_MEMORY_CARD_MB = '1024'; VICTORY_DISPLAY_MODE = '1920x1080'
    VICTORY_PIPELINE_BOOK = '1'; VICTORY_NO_WATCHDOG = '1'; VICTORY_D3D12_DRED = 'light'; VICTORY_SKIP_PIPELINES = 'none'
    VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '2'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_MAP_THREADS = '1'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '0'
    VICTORY_SHOW_AFTER = '1'; VICTORY_CARD_BUFFERS_MIN_KB = '64'
    # The title's buffer of constants as a copy in the card's memory (the faster way on NVIDIA).
    VICTORY_PORT_CONSTANTS = '0'
    # The stand-in for the ray-traced indirect light: a faint constant inside rooms, raised where a
    # room is dark; outdoors the game's own light with a floor.
    VICTORY_AMBIENT = 'constant:0.1:0.5'; VICTORY_AMBIENT_OUTSIDE = '1:0.16'
    VICTORY_AMBIENT_KEY = '0.2:8:room:air:geo'; VICTORY_AMBIENT_AIR = '0.8'
    # Day and night outdoors: no whitish water by day.
    VICTORY_AMBIENT_DAY = '0.5:2'; VICTORY_AMBIENT_CONTRAST = '4:8'; VICTORY_AMBIENT_CUT = '3'
    VICTORY_AMBIENT_AIR_SOFT = '1'; VICTORY_AMBIENT_EDGE = '4'
    # Programs that need the paired 64-lane form; the last, the sky's CS_SortRayTiles, takes the
    # light blocks off the clouds and the rectangle off the sky by the bridge. Translation switch.
    VICTORY_WAVE_PAIRED_FOR = '5dc3b25986622949,6f225b641c5b0708,1aa247ed3653b616,a1bf269d5b19f025'
    # The glass of the cell window's prepass tests depth first, so it no longer draws over Lucia's
    # hair and shoulder. Translation switch.
    VICTORY_EARLY_DEPTH_FOR = 'd16aa6328e7f5025'
}
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
} else {
    # Thin lists, the shared guard and the journal, the list of changed copies, the lean compare.
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_JOIN_PARTS = '8'; $settings.VICTORY_UPLOAD_AHEAD = '1'
    $settings.VICTORY_PORT_GUARD = '1'; $settings.VICTORY_PORT_JOURNAL = '1'
    $settings.VICTORY_CARD_TOUCHED = '1'; $settings.VICTORY_CARD_COMPARE_EVERY = '30'
}
# Every ray test answers "nothing hit", unless the title's own ray tracing is asked for. The shader
# cache is keyed on this one: `victory shaders` has to run with the same value.
if ($RayTracing) { $settings.VICTORY_BVH_BUILDER = '1' } else { $settings.VICTORY_RT_MISS = '1' }
if ($LowVram) {
    # One allocation per texture: on 6 GB the pool's 64 MiB blocks held ~3 GB committed but empty,
    # so the card went over budget and new textures were refused (Marvisak/VIctory#3552).
    $settings.VICTORY_DISPLAY_MODE = '1280x720'; $settings.VICTORY_TEXTURE_POOL = '0'
    $settings.VICTORY_LATE_WAIT_LISTS = '256'; $settings.VICTORY_AMBIENT_AIR = '0.3'
    # Title buffers and memory windows on the card, room made by one mip level less of large
    # sampled textures: ~280 -> ~100 ms a frame on a GTX 1660 6 GB (Impre-visible/victory-gtx1660).
    $settings.VICTORY_CARD_BUFFERS_MB = '1024'; $settings.VICTORY_CARD_WINDOWS_MB = '256'
    $settings.VICTORY_TEXTURE_MIP_DROP = '1'
    # Pieces of staging go to the fullest block, and few empty blocks are kept on a small card.
    $settings.VICTORY_POOL_FULLEST = '1'
}
if ($LowRam) {
    # 16 GB PCs (untested in the game): windows of title memory cut to what is asked (4.1 GB of PC
    # memory shared with the card were 4 MiB-grid windows on an RTX 2060 run), no command-list
    # breadcrumbs, smaller caches of scratch, send memory and idle lists.
    $settings.VICTORY_WINDOW_KB = '256'; $settings.VICTORY_WINDOW_TAILS = '1'; $settings.VICTORY_D3D12_DRED = '0'
    $settings.VICTORY_LOW_RAM = '1'
}
if ($InPlace) {
    # The card reads title memory where it is, no PC copy of its windows (up to ~3.7 GB less on
    # 16 GB, untested). The probe says in the log whether the driver takes it.
    $settings.VICTORY_INPLACE_PROBE = '1'; $settings.VICTORY_INPLACE = '1'
}
if ($Rtx3080) {
    # The Series X profile's switches as the launcher sets them; an empty one is left out.
    $Console = 'series-x'
    $sx = ((Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'launcher\options.json') | ConvertFrom-Json).options | Where-Object id -eq 'profile').values | Where-Object value -eq 'series-x'
    foreach ($p in $sx.effect.env.PSObject.Properties) { if ("$($p.Value)" -eq '') { $settings.Remove($p.Name) } else { $settings[$p.Name] = "$($p.Value)" } }
    # The 10 GB card's own: composed at the 1440p monitor's size, the scene at three quarters.
    $settings.VICTORY_COMPOSE_SIZE = '2560x1440'; $settings.VICTORY_RENDER_SCALE = '0.75'
}
if ($MouseKeyboard) {
    # The player's own copy of the key bindings, made from the repository's the first time.
    $bindings = Join-Path $env:LOCALAPPDATA 'victory\bindings.ini'
    if (-not (Test-Path -LiteralPath $bindings)) {
        New-Item -ItemType Directory -Force (Split-Path $bindings) | Out-Null
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\bindings.ini') $bindings
    }
    $settings.VICTORY_MNK_BINDINGS = $bindings
}
if ($PSBoundParameters.ContainsKey('Fps')) {
    $settings.VICTORY_FRAME_TIMING = '1'
    $settings.VICTORY_FRAME_INTERVAL_US = if ($Fps -eq 0) { '0' } else { [string][int][Math]::Round(1000000.0 / $Fps) }
}
# A setting given empty in -More is left out (the run does without it), not set to an empty string.
foreach ($k in $More.Keys) { if ("$($More[$k])" -eq '') { $settings.Remove($k) } else { $settings[$k] = $More[$k] } }

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
# (Paths are taken as they are written: a folder named "Title [dump]" is not a wildcard.)
if (-not (Test-Path -LiteralPath $victory)) { Write-Host "No $victory. Build it first (README.md)."; exit 1 }
if (-not (Test-Path -LiteralPath $Exe)) { Write-Host "No $Exe."; exit 1 }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR'
Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$Exe = (Resolve-Path -LiteralPath $Exe).Path
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
try { & $victory run $Exe --console $Console --execute } finally { Pop-Location }
