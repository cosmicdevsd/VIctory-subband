//! The RTX 3080 10 GB profile, built into the engine, for front ends that
//! start `victory.exe` with no settings of their own: XSEmu's custom runner
//! passes only its paths (`VICTORY_CONFIG`, `VICTORY_CACHE_DIR`,
//! `VICTORY_DATA_DIR`) and `run <exe> --execute --console <x>`.
//!
//! The switches are the launcher's, read from the same files it reads
//! (`apps/vi-launcher/base.json`, `scripts/launcher/options.json`): the base,
//! the fast set and no ray tracing, then with `--console series-x` (the
//! default) the Series X profile and the `rtx_3080` option on top (its scene
//! at half size, for the memory frames in flight take uncapped). With
//! `--console series-s` the 8 GB build's default run. Both without a frame
//! cap (the launcher's "uncapped" choice), aimed at about 45 fps on a 10 GB
//! card with Series S.
//!
//! Before a run with `--execute` it pre-caches ([`precache`]): the game's
//! shaders translated (when this `victory.exe` has not translated them yet),
//! then the pipelines earlier runs recorded built into the NVIDIA driver's
//! cache (`warm --used`, which skips those already made for this driver).
//!
//! Nothing is applied when the environment already carries a setting other
//! than those paths (scripts\play.ps1 or the VI-BR launcher chose the run), or
//! with `VICTORY_BUILTIN_PROFILE=0`. `--set` still wins: it is applied after.
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::Value;

const BASE_JSON: &str = include_str!("../../vi-launcher/base.json");
const OPTIONS_JSON: &str = include_str!("../../../scripts/launcher/options.json");

/// Settings a front end may set without choosing the run.
const NEUTRAL: &[&str] = &[
    "VICTORY_CONFIG",
    "VICTORY_GAME_DIR",
    "VICTORY_CACHE_DIR",
    "VICTORY_DATA_DIR",
    "VICTORY_FIDELITYFX_DIR",
    "VICTORY_TEST_TITLES",
    "VICTORY_LOG",
    "VICTORY_KEYS",
    "VICTORY_BUILTIN_PROFILE",
    "VICTORY_LOG_FILE",
    "VICTORY_PRECACHE",
    "VICTORY_PRECACHE_JOBS",
];

/// Set when [`apply`] applied the built-in profile.
static APPLIED: AtomicBool = AtomicBool::new(false);

/// Whether this process runs with the built-in profile.
pub(crate) fn applied() -> bool {
    APPLIED.load(Ordering::Relaxed)
}

/// The switches of the built-in run: `Some(value)` to set, `None` to leave
/// out (a profile's empty value takes a base switch away).
pub(crate) fn settings(series_x: bool) -> BTreeMap<String, Option<String>> {
    let base: Value = serde_json::from_str(BASE_JSON).expect("apps/vi-launcher/base.json");
    let options: Value = serde_json::from_str(OPTIONS_JSON).expect("scripts/launcher/options.json");
    let mut out = BTreeMap::new();
    let mut add = |env: &Value| {
        for (k, v) in env.as_object().into_iter().flatten() {
            let v = v.as_str().unwrap_or_default();
            out.insert(k.clone(), (!v.is_empty()).then(|| v.to_owned()));
        }
    };
    for part in ["base", "fast", "no_ray_tracing"] {
        add(&base[part]);
    }
    let option = |id: &str| {
        options["options"]
            .as_array()
            .and_then(|all| all.iter().find(|o| o["id"] == id))
            .cloned()
            .unwrap_or(Value::Null)
    };
    // The performance panel, on by default in the launcher.
    add(&option("performance_panel")["on"]["env"]);
    if series_x {
        let profile = option("profile");
        if let Some(x) = profile["values"].as_array().and_then(|v| v.iter().find(|c| c["value"] == "series-x")) {
            add(&x["effect"]["env"]);
        }
        add(&option("rtx_3080")["on"]["env"]);
        // Uncapped, more frames are in flight: on an 8 GB card the half-size
        // scene already went 0.9 GB over budget so (docs/BENCHMARKS.md), and a
        // larger scene buys no frame rate ("the card is not limited by
        // pixels"). The half-size scene keeps a 10 GB card inside its budget.
        add(&serde_json::json!({ "VICTORY_RENDER_SCALE": UNCAPPED_SCENE_SCALE }));
    }
    // A 32 GB PC: the launcher's "Low RAM" option on both consoles. A run held
    // 33 GB at its peak there with 86 MB left free (12 fps, textures given
    // up); these keep less memory spare for reuse and make the windows of
    // title memory to what is asked for (none of them is a translation
    // switch, so the shader cache stays).
    add(&option("low_ram")["on"]["env"]);
    // But the title-memory windows stay on the default 4 MiB grid. On this PC
    // the 256 KiB grid held 4.5 GB in 7,077 windows (a 4 MiB run elsewhere:
    // 4.1 GB in about 1,500) and sent 7,645 ranges a frame, while the thread
    // that prepares the card's work took 80 ms a frame: no memory saved, the
    // CPU's time spent.
    add(&serde_json::json!({ "VICTORY_WINDOW_KB": "", "VICTORY_WINDOW_TAILS": "" }));
    // The CPU side, from the run of 30 Nov on a Ryzen 7 5800X (Series S, open
    // world): the thread that prepares the card's work took 50 ms a frame and
    // the title's page-mapping calls 689 s in 45 minutes (0.2 to 553 ms
    // each), waiting for the process's address-space lock that every
    // protection change of our write guards takes too. None of these is a
    // translation switch.
    // - The list threads by the processor count, as VIctory-Neo found: eight
    //   on a processor of one group of cores stood in the title's way (frames
    //   over 50 ms halved with three on six cores, the same frame rate). A
    //   quarter of the logical processors, two to eight: four on a 5800X.
    // - A store that faults into a guarded block is done beside the guard, so
    //   the block keeps its protection (VIctory-NVIDIA has it on): fewer
    //   protection changes in the lock the mapping calls wait for.
    // - The GPU's page-mapping copies map runs of pages as one view and pass
    //   over pages that show their page already, where they made an unmap and
    //   a map per 64 KiB page (13 % of the title's main thread while walking,
    //   by an earlier profile).
    let list_threads = std::thread::available_parallelism().map_or(8, |n| n.get() / 4).clamp(2, 8);
    add(&serde_json::json!({
        "VICTORY_THIN_THREADS": list_threads.to_string(),
        "VICTORY_STORE_BESIDE": "1",
        "VICTORY_MAP_RUNS": "1",
        "VICTORY_MAP_SAME": "1",
    }));
    // Pink and purple foliage outdoors (README: "purple dots on trees"): the
    // screen probes' resolve leaves leftovers of other memory in the light
    // image, magenta or violet, which the raise let through. This drops them
    // where the raise runs outdoors; the sky and sunsets are not touched.
    // Not a translation switch.
    add(&serde_json::json!({ "VICTORY_AMBIENT_DROP_VIOLET": "1" }));
    // No frame cap on either console: the launcher's "uncapped" frame-rate
    // choice (no interval; the title's own timers step by the frames it
    // renders, so the game keeps its speed). Bink movies keep the title's
    // 30 Hz floor.
    let rate = option("frame_rate");
    if let Some(uncapped) = rate["values"].as_array().and_then(|v| v.iter().find(|c| c["value"] == "uncapped")) {
        add(&uncapped["effect"]["env"]);
    }
    out
}

/// The Series X scene scale of the uncapped built-in run.
const UNCAPPED_SCENE_SCALE: &str = "0.5";

/// The runs' log files kept beside the title's data.
const LOGS_KEPT: usize = 5;

/// A `run` under a front end that names the data folder (XSEmu does) and
/// keeps no output: its log goes to `<data dir>/logs/run-<time>.log` too
/// (`VICTORY_LOG_FILE`), the newest five kept. Set before logging starts.
///
/// # Safety
/// Only while the process has one thread and nothing has read the settings.
pub(crate) unsafe fn log_file_for_run() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some("run") || std::env::var_os("VICTORY_LOG_FILE").is_some() {
        return;
    }
    let Some(data) = std::env::var_os("VICTORY_DATA_DIR").filter(|d| !d.is_empty()) else { return };
    let dir = std::path::PathBuf::from(data).join("logs");
    let _ = std::fs::create_dir_all(&dir);
    // The oldest go, so this one is the fifth.
    if let Ok(entries) = std::fs::read_dir(&dir) {
        let mut logs: Vec<_> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("run-") && n.ends_with(".log")))
            .collect();
        logs.sort();
        while logs.len() >= LOGS_KEPT {
            let _ = std::fs::remove_file(logs.remove(0));
        }
    }
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // SAFETY: forwarded from this function's contract.
    unsafe { std::env::set_var("VICTORY_LOG_FILE", dir.join(format!("run-{secs}.log"))) };
}

/// Whether the arguments ask for the Series S (`--console series-s` or
/// `--console=series-s`); every other run is a Series X one.
fn series_s(args: &[String]) -> bool {
    args.windows(2).any(|w| w[0] == "--console" && w[1] == "series-s") || args.iter().any(|a| a == "--console=series-s")
}

/// Applies the built-in run to the process environment when nothing else
/// chose one. Returns how many switches it set, or None when it stood aside.
///
/// # Safety
/// Only while the process has one thread and nothing has read the settings.
pub(crate) unsafe fn apply() -> Option<usize> {
    if std::env::var_os("VICTORY_BUILTIN_PROFILE").is_some_and(|v| v == "0") {
        return None;
    }
    let chosen = std::env::vars_os().any(|(k, _)| {
        k.to_str()
            .is_some_and(|k| k.starts_with("VICTORY_") && !NEUTRAL.contains(&k))
    });
    if chosen {
        return None;
    }
    let args: Vec<String> = std::env::args().collect();
    let mut set = 0;
    for (k, v) in settings(!series_s(&args)) {
        if let Some(v) = v {
            // SAFETY: forwarded from this function's contract.
            unsafe { std::env::set_var(k, v) };
            set += 1;
        }
    }
    APPLIED.store(true, Ordering::Relaxed);
    Some(set)
}

/// The stamp beside the shader cache: which `victory.exe` translated the
/// game's shaders, and from which game folder.
fn shaders_stamp(me: &Path, game_dir: &Path) -> String {
    let meta = std::fs::metadata(me).ok();
    let modified = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    format!("{} {} {}", meta.map_or(0, |m| m.len()), modified, game_dir.display())
}

/// Processes for the warm-up: 4 on a 32 GB PC (each builds pipelines in its
/// own process; XSEmu says VIctory's warm-up at its default wants 64 GB), or
/// `VICTORY_PRECACHE_JOBS`.
fn warm_jobs() -> usize {
    std::env::var("VICTORY_PRECACHE_JOBS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(4)
}

/// Runs one pre-cache step as a child of this executable; a failure is
/// reported and the run goes on (whatever is missing is made at first use).
fn step(me: &Path, what: &str, args: &[&OsStr]) -> bool {
    eprintln!("victory-subband: pre-cache: {what}...");
    match Command::new(me).args(args).env_remove("VICTORY_LOG_FILE").status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            eprintln!("victory-subband: pre-cache: {what} ended with {s}; the run goes on");
            false
        }
        Err(e) => {
            eprintln!("victory-subband: pre-cache: {what} could not start ({e}); the run goes on");
            false
        }
    }
}

/// Whether this process's arguments ask for the Series S.
fn this_is_series_s() -> bool {
    series_s(&std::env::args().collect::<Vec<_>>())
}

/// The stamp file and its line for `game_dir` with this build and a
/// console: one stamp per console, since their profiles translate with
/// different switches.
fn stamp_for(game_dir: &Path, series_s: bool) -> Option<(std::path::PathBuf, String)> {
    let me = std::env::current_exe().ok()?;
    let cfg = victory_core::Config::load().ok()?;
    let _ = std::fs::create_dir_all(&cfg.cache_dir);
    let console = if series_s { "series-s" } else { "series-x" };
    Some((cfg.cache_dir.join(format!("victory-3080-shaders-{console}.txt")), shaders_stamp(&me, game_dir)))
}

/// Notes that this build translated `game_dir`'s shaders with the built-in
/// profile (`translate --cache`, XSEmu's warm-up), so the next run skips it.
pub(crate) fn mark_translated(game_dir: &Path) {
    if let Some((file, stamp)) = stamp_for(game_dir, this_is_series_s()) {
        let _ = std::fs::write(file, stamp);
    }
}

/// XSEmu's warm-up names no console, so it translates as a Series X. This
/// translates the Series S's set too, in a child given the Series S
/// profile's switches, so that a Series S run does not translate them at its
/// start (minutes with no window).
pub(crate) fn translate_series_s_too(game_dir: &Path) {
    if this_is_series_s() {
        return;
    }
    let Ok(me) = std::env::current_exe() else { return };
    let mut child = Command::new(&me);
    child.args([OsStr::new("shaders"), game_dir.as_os_str()]).env_remove("VICTORY_LOG_FILE");
    // The child sees settings of ours, so its own built-in profile stands aside.
    for (k, _) in settings(true).into_iter().chain(settings(false)) {
        child.env_remove(k);
    }
    for (k, v) in settings(false) {
        if let Some(v) = v {
            child.env(k, v);
        }
    }
    eprintln!("victory-subband: pre-cache: translating the Series S shaders too...");
    match child.status() {
        Ok(s) if s.success() => {
            if let Some((file, stamp)) = stamp_for(game_dir, true) {
                let _ = std::fs::write(file, stamp);
            }
        }
        Ok(s) => eprintln!("victory-subband: pre-cache: the Series S shaders ended with {s}; a Series S run translates the rest"),
        Err(e) => eprintln!("victory-subband: pre-cache: the Series S shaders could not start ({e})"),
    }
}

/// Builds the pipelines earlier runs recorded into the NVIDIA driver cache
/// (`warm --used`, which skips those made for this driver already), when
/// there are any.
pub(crate) fn warm_recorded() {
    let Ok(me) = std::env::current_exe() else { return };
    let Ok(cfg) = victory_core::Config::load() else { return };
    let pipelines = cfg.cache_dir.join("pipelines");
    let recorded = |name: &str| std::fs::metadata(pipelines.join(name)).is_ok_and(|m| m.len() > 0);
    if !(recorded("known-pipelines.bin") && recorded("early-pipelines.txt")) {
        eprintln!("victory-subband: pre-cache: no pipelines recorded yet; a run records them and the next warm-up builds them");
        return;
    }
    let jobs = warm_jobs().to_string();
    step(
        &me,
        "building recorded pipelines into the NVIDIA driver cache",
        &[OsStr::new("warm"), OsStr::new("--used"), OsStr::new("--jobs"), OsStr::new(&jobs)],
    );
}

/// Pre-caches before a run of `exe`: its folder's shaders translated once per
/// `victory.exe` (unless XSEmu's warm-up did it), then the recorded
/// pipelines built for the NVIDIA driver. `VICTORY_PRECACHE=0` skips it.
pub(crate) fn precache(exe: &Path) {
    if std::env::var_os("VICTORY_PRECACHE").is_some_and(|v| v == "0") {
        return;
    }
    let Ok(me) = std::env::current_exe() else { return };
    let game_dir = exe.parent().unwrap_or(Path::new("."));
    let Some((stamp_file, stamp)) = stamp_for(game_dir, this_is_series_s()) else { return };
    if std::fs::read_to_string(&stamp_file).ok().as_deref().map(str::trim) == Some(stamp.as_str()) {
        eprintln!("victory-subband: pre-cache: shaders already translated by this build");
    } else if step(
        &me,
        "translating the game's shaders (minutes, once per build; run XSEmu's Warm-up to do it ahead)",
        &[OsStr::new("shaders"), game_dir.as_os_str()],
    ) {
        let _ = std::fs::write(&stamp_file, &stamp);
    }
    warm_recorded();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_x_is_the_3080_profile() {
        let s = settings(true);
        assert_eq!(s["VICTORY_COMPOSE_SIZE"].as_deref(), Some("2560x1440"));
        assert_eq!(s["VICTORY_RENDER_SCALE"].as_deref(), Some("0.5"));
        assert_eq!(s["VICTORY_WAVE_WIDE_FALLBACK"].as_deref(), Some("1"));
        assert_eq!(s["VICTORY_RT_MISS"].as_deref(), Some("1"));
        assert_eq!(s["VICTORY_PANEL"].as_deref(), Some("1"));
        // The Series X profile takes the base's outdoor light away.
        assert_eq!(s["VICTORY_AMBIENT_OUTSIDE"], None);
        assert_eq!(s["VICTORY_AMBIENT"].as_deref(), Some("0.8"));
    }

    #[test]
    fn series_s_is_the_base_run() {
        let s = settings(false);
        assert_eq!(s["VICTORY_AMBIENT_OUTSIDE"].as_deref(), Some("1:0.16"));
        assert!(!s.contains_key("VICTORY_COMPOSE_SIZE"));
        assert!(!s.contains_key("VICTORY_RENDER_SCALE"));
        assert_eq!(s["VICTORY_THIN"].as_deref(), Some("1"));
    }

    #[test]
    fn cpu_side_switches_on_either_console() {
        let cores = std::thread::available_parallelism().unwrap().get();
        for series_x in [true, false] {
            let s = settings(series_x);
            let threads: usize = s["VICTORY_THIN_THREADS"].as_deref().unwrap().parse().unwrap();
            assert_eq!(threads, (cores / 4).clamp(2, 8), "series_x={series_x}");
            for k in ["VICTORY_STORE_BESIDE", "VICTORY_MAP_RUNS", "VICTORY_MAP_SAME"] {
                assert_eq!(s[k].as_deref(), Some("1"), "{k} series_x={series_x}");
            }
        }
    }

    #[test]
    fn violet_leftovers_dropped_on_either_console() {
        for series_x in [true, false] {
            assert_eq!(settings(series_x)["VICTORY_AMBIENT_DROP_VIOLET"].as_deref(), Some("1"), "series_x={series_x}");
        }
    }

    #[test]
    fn low_ram_on_either_console() {
        for series_x in [true, false] {
            let s = settings(series_x);
            assert_eq!(s["VICTORY_LOW_RAM"].as_deref(), Some("1"), "series_x={series_x}");
            assert_eq!(s["VICTORY_D3D12_DRED"].as_deref(), Some("0"), "series_x={series_x}");
            // The default 4 MiB windows: the finer grid saved nothing here.
            assert_eq!(s.get("VICTORY_WINDOW_KB"), Some(&None), "series_x={series_x}");
            assert_eq!(s.get("VICTORY_WINDOW_TAILS"), Some(&None), "series_x={series_x}");
        }
    }

    #[test]
    fn no_frame_cap_on_either_console() {
        for series_x in [true, false] {
            let s = settings(series_x);
            assert_eq!(s["VICTORY_FRAME_INTERVAL_US"].as_deref(), Some("0"), "series_x={series_x}");
            assert_eq!(s["VICTORY_FRAME_TIMING"].as_deref(), Some("1"), "series_x={series_x}");
        }
    }

    #[test]
    fn the_console_argument() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(series_s(&a(&["victory", "run", "x.exe", "--execute", "--console", "series-s"])));
        assert!(series_s(&a(&["victory", "run", "x.exe", "--console=series-s"])));
        assert!(!series_s(&a(&["victory", "run", "x.exe", "--console", "series-x"])));
        assert!(!series_s(&a(&["victory", "shaders", "D:\\game"])));
    }

    #[test]
    fn the_pipeline_book_is_on() {
        // warm --used builds what runs with the book write down, on both consoles.
        assert_eq!(settings(true)["VICTORY_PIPELINE_BOOK"].as_deref(), Some("1"));
        assert_eq!(settings(false)["VICTORY_PIPELINE_BOOK"].as_deref(), Some("1"));
    }

    #[test]
    fn the_shaders_stamp_names_the_build_and_the_game() {
        let me = std::env::current_exe().unwrap();
        let a = shaders_stamp(&me, Path::new(r"D:\a"));
        assert_eq!(a, shaders_stamp(&me, Path::new(r"D:\a")));
        assert_ne!(a, shaders_stamp(&me, Path::new(r"D:\b")));
    }
}
