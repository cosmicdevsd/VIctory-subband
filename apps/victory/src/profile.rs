//! The RTX 3080 10 GB profile, built into the engine, for front ends that
//! start `victory.exe` with no settings of their own: XSEmu's custom runner
//! passes only its paths (`VICTORY_CONFIG`, `VICTORY_CACHE_DIR`,
//! `VICTORY_DATA_DIR`) and `run <exe> --execute --console <x>`.
//!
//! The switches are the launcher's, read from the same files it reads
//! (`apps/vi-launcher/base.json`, `scripts/launcher/options.json`): the base,
//! the fast set and no ray tracing, then with `--console series-x` the Series X
//! profile and the `rtx_3080` option on top. With `--console series-s` the
//! base alone, the 8 GB build's default run.
//!
//! Nothing is applied when the environment already carries a setting other
//! than those paths (scripts\play.ps1 or the VI-BR launcher chose the run), or
//! with `VICTORY_BUILTIN_PROFILE=0`. `--set` still wins: it is applied after.
use std::collections::BTreeMap;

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
];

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
    }
    out
}

/// Whether the arguments ask for the Series S profile (`--console series-s`
/// or `--console=series-s`); every other run is the Series X one.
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
    Some(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_x_is_the_3080_profile() {
        let s = settings(true);
        assert_eq!(s["VICTORY_COMPOSE_SIZE"].as_deref(), Some("2560x1440"));
        assert_eq!(s["VICTORY_RENDER_SCALE"].as_deref(), Some("0.75"));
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
    fn the_console_argument() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(series_s(&a(&["victory", "run", "x.exe", "--execute", "--console", "series-s"])));
        assert!(series_s(&a(&["victory", "run", "x.exe", "--console=series-s"])));
        assert!(!series_s(&a(&["victory", "run", "x.exe", "--console", "series-x"])));
        assert!(!series_s(&a(&["victory", "shaders", "D:\\game"])));
    }
}
