//! Keeping the launcher and the engine up to date. The fork's GitHub Pages
//! site serves `latest.json`, the manifest of the newest launcher release, and
//! `engine.json` (a dev launcher reads `engine-dev.json`) for the engine; when
//! Pages cannot be reached, the newest GitHub release is asked for the same
//! launcher manifest, and the newest `engine-v*` release (a dev launcher,
//! `dev-engine-v*`) for the engine's. A manifest names, for each platform, the
//! bundle's address, size and SHA-256: a bundle that does not match is never
//! unpacked. Only HTTPS addresses on GitHub's own hosts are followed.
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::paths;

/// A dev build (VI_CHANNEL=dev when it was built): its name and version say so;
/// a stable one keeps the plain name.
pub const DEV: bool = match option_env!("VI_CHANNEL") {
    Some(c) => c.len() == 3 && c.as_bytes()[0] == b'd' && c.as_bytes()[1] == b'e' && c.as_bytes()[2] == b'v',
    None => false,
};

/// The version as the window shows it: "dev 0.1.0" for a dev build.
/// The day a release built this launcher (the release workflow sets it); none for a local build.
pub const BUILD_DATE: Option<&str> = option_env!("VI_BUILD_DATE");

pub fn shown_version() -> String {
    let version = if DEV { format!("dev {}", current_version()) } else { format!("v{}", current_version()) };
    match BUILD_DATE {
        Some(day) if !day.is_empty() => format!("{version} ({day})"),
        _ => version,
    }
}

pub fn current_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The key of this platform's bundle in the manifest.
pub fn platform() -> &'static str {
    if cfg!(windows) { "windows-x64" } else { "linux-x64" }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub format: u32,
    pub version: String,
    #[serde(default)]
    pub published: Option<String>,
    #[serde(default)]
    pub notes_url: Option<String>,
    pub assets: std::collections::BTreeMap<String, Asset>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Asset {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

/// Where the manifest is asked for, in order, and which hosts any address
/// (the manifest's, a bundle's, a redirect's) may be on.
#[derive(Debug, Clone)]
pub struct Sources {
    pub pages: String,
    pub releases_api: String,
    pub hosts: Vec<String>,
    /// Only for the tests' local server.
    pub allow_http: bool,
}

impl Sources {
    fn hosts() -> Vec<String> {
        [
            "edsuuu.github.io",
            "api.github.com",
            "github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
        ]
        .map(String::from)
        .to_vec()
    }

    pub fn fork() -> Self {
        Self {
            pages: "https://edsuuu.github.io/VI-BR-PORT/latest.json".into(),
            releases_api: "https://api.github.com/repos/edsuuu/VI-BR-PORT/releases/latest".into(),
            hosts: Self::hosts(),
            allow_http: false,
        }
    }

    /// The engine's manifest: `engine.json` for a stable launcher, `engine-dev.json`
    /// for a dev one. The release list is the fallback, because an engine release
    /// is never the repository's latest release (that stays a launcher release).
    pub fn engine() -> Self {
        Self {
            pages: format!("https://edsuuu.github.io/VI-BR-PORT/{}", engine_manifest_name(DEV)),
            releases_api: "https://api.github.com/repos/edsuuu/VI-BR-PORT/releases?per_page=100".into(),
            hosts: Self::hosts(),
            allow_http: false,
        }
    }
}

/// The Pages file an engine release writes. Stable and dev are different files,
/// so a dev pre-release never replaces the engine a stable launcher follows.
pub fn engine_manifest_name(dev: bool) -> &'static str {
    if dev { "engine-dev.json" } else { "engine.json" }
}

/// The tag prefix of that channel's engine releases (`engine-v1.2.3`, `dev-engine-v1.2.3`).
pub fn engine_tag_prefix(dev: bool) -> &'static str {
    if dev { "dev-engine-v" } else { "engine-v" }
}

#[derive(Debug)]
pub enum UpdateError {
    Host(String),
    Network(String),
    Manifest(String),
    NoAsset(&'static str),
    Mismatch { expected: String, got: String },
    Unpack(String),
    /// The address answered 404.
    NotFound(String),
    /// Neither Pages nor the releases have a release yet.
    NoRelease,
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(u) => write!(f, "address not on the fork's hosts: {u}"),
            Self::Network(e) => write!(f, "network: {e}"),
            Self::Manifest(e) => write!(f, "manifest: {e}"),
            Self::NoAsset(p) => write!(f, "the release has no bundle for {p}"),
            Self::Mismatch { expected, got } => write!(f, "the download does not match the manifest (sha256 {got}, expected {expected})"),
            Self::Unpack(e) => write!(f, "unpacking: {e}"),
            Self::NotFound(u) => write!(f, "not found: {u}"),
            Self::NoRelease => write!(f, "no release published yet"),
        }
    }
}

/// A newer release and where its manifest came from.
#[derive(Debug, Clone)]
pub struct Found {
    pub manifest: Manifest,
    pub source: &'static str,
}

const MANIFEST_LIMIT: u64 = 1 << 20;
const BUNDLE_LIMIT: u64 = 2 << 30;

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(60 * 30)))
        .timeout_connect(Some(Duration::from_secs(15)))
        .user_agent(concat!("vi-launcher/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

fn check_host(sources: &Sources, url: &str) -> Result<(), UpdateError> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| UpdateError::Host(url.into()))?;
    let secure = scheme.eq_ignore_ascii_case("https") || (sources.allow_http && scheme.eq_ignore_ascii_case("http"));
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let name = if host.starts_with('[') { host } else { host.split(':').next().unwrap_or("") };
    if secure && sources.hosts.iter().any(|h| h.eq_ignore_ascii_case(name)) {
        Ok(())
    } else {
        Err(UpdateError::Host(url.into()))
    }
}

/// GETs an address, following up to five redirects, each checked against
/// the hosts.
fn get(sources: &Sources, url: &str, accept: &str) -> Result<ureq::http::Response<ureq::Body>, UpdateError> {
    let agent = agent();
    let mut url = url.to_owned();
    for _ in 0..6 {
        check_host(sources, &url)?;
        let response = agent
            .get(&url)
            .header("Accept", accept)
            .call()
            .map_err(|e| UpdateError::Network(e.to_string()))?;
        let status = response.status();
        if status.is_redirection() {
            let next = response
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| UpdateError::Network(format!("{status} without a location")))?;
            url = next.to_owned();
            continue;
        }
        if status.as_u16() == 404 {
            return Err(UpdateError::NotFound(url));
        }
        if !status.is_success() {
            return Err(UpdateError::Network(format!("{status} from {url}")));
        }
        return Ok(response);
    }
    Err(UpdateError::Network("too many redirects".into()))
}

fn read_manifest(sources: &Sources, url: &str) -> Result<Manifest, UpdateError> {
    let mut response = get(sources, url, "application/json")?;
    let text = response
        .body_mut()
        .with_config()
        .limit(MANIFEST_LIMIT)
        .read_to_string()
        .map_err(|e| UpdateError::Network(e.to_string()))?;
    parse_manifest(sources, &text)
}

/// The manifest's own checks, apart from fetching it: format 1, a version, and
/// for each bundle an address on the fork's hosts and a SHA-256.
fn parse_manifest(sources: &Sources, text: &str) -> Result<Manifest, UpdateError> {
    let manifest: Manifest = serde_json::from_str(text).map_err(|e| UpdateError::Manifest(e.to_string()))?;
    if manifest.format != 1 {
        return Err(UpdateError::Manifest(format!("format {}", manifest.format)));
    }
    semver::Version::parse(&manifest.version).map_err(|e| UpdateError::Manifest(e.to_string()))?;
    for asset in manifest.assets.values() {
        check_host(sources, &asset.url)?;
        if asset.sha256.len() != 64 || !asset.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(UpdateError::Manifest("a sha256 that is not 64 hex digits".into()));
        }
    }
    Ok(manifest)
}

#[derive(Deserialize)]
struct Release {
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
}

/// The manifest of the newest release: from Pages, else from the newest
/// GitHub release's `latest.json` asset.
pub fn latest(sources: &Sources) -> Result<Found, UpdateError> {
    let pages_error = match read_manifest(sources, &sources.pages) {
        Ok(manifest) => return Ok(Found { manifest, source: "GitHub Pages" }),
        Err(e) => e,
    };
    let mut response = get(sources, &sources.releases_api, "application/vnd.github+json").map_err(|e| match (&pages_error, &e) {
        (UpdateError::NotFound(_), UpdateError::NotFound(_)) => UpdateError::NoRelease,
        _ => UpdateError::Network(format!("{pages_error}; releases: {e}")),
    })?;
    let text = response
        .body_mut()
        .with_config()
        .limit(MANIFEST_LIMIT)
        .read_to_string()
        .map_err(|e| UpdateError::Network(e.to_string()))?;
    let release: Release = serde_json::from_str(&text).map_err(|e| UpdateError::Manifest(e.to_string()))?;
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == "latest.json")
        .ok_or_else(|| UpdateError::Manifest(format!("{pages_error}; the newest release has no latest.json")))?;
    let manifest = read_manifest(sources, &asset.browser_download_url)?;
    Ok(Found { manifest, source: "GitHub Releases" })
}

/// A release newer than this launcher, if there is one.
pub fn check(sources: &Sources) -> Result<Option<Found>, UpdateError> {
    let found = latest(sources)?;
    let ours = semver::Version::parse(current_version()).expect("the crate's version");
    let theirs = semver::Version::parse(&found.manifest.version).map_err(|e| UpdateError::Manifest(e.to_string()))?;
    Ok((theirs > ours).then_some(found))
}

/// The engine manifest: from Pages, else from the newest release of this
/// launcher's channel whose tag has the engine prefix and which carries the
/// manifest as an asset. Engine releases are not the repository's latest.
pub fn engine_latest(sources: &Sources) -> Result<Found, UpdateError> {
    let pages_error = match read_manifest(sources, &sources.pages) {
        Ok(manifest) => return Ok(Found { manifest, source: "GitHub Pages" }),
        Err(e) => e,
    };
    let mut response = get(sources, &sources.releases_api, "application/vnd.github+json").map_err(|e| match (&pages_error, &e) {
        (UpdateError::NotFound(_), UpdateError::NotFound(_)) => UpdateError::NoRelease,
        _ => UpdateError::Network(format!("{pages_error}; releases: {e}")),
    })?;
    let text = response
        .body_mut()
        .with_config()
        .limit(MANIFEST_LIMIT)
        .read_to_string()
        .map_err(|e| UpdateError::Network(e.to_string()))?;
    let url = release_manifest_url(&text, engine_manifest_name(DEV), engine_tag_prefix(DEV)).map_err(|e| match (&pages_error, &e) {
        (UpdateError::NotFound(_), UpdateError::NoRelease) => UpdateError::NoRelease,
        _ => UpdateError::Manifest(format!("{pages_error}; {e}")),
    })?;
    let manifest = read_manifest(sources, &url)?;
    Ok(Found { manifest, source: "GitHub Releases" })
}

/// The address of `asset` on the first release whose tag starts with `prefix`.
/// GitHub lists releases newest first, so the first match is the newest.
fn release_manifest_url(text: &str, asset: &str, prefix: &str) -> Result<String, UpdateError> {
    let releases: Vec<Release> = serde_json::from_str(text).map_err(|e| UpdateError::Manifest(e.to_string()))?;
    releases
        .iter()
        .filter(|r| r.tag_name.starts_with(prefix))
        .find_map(|r| r.assets.iter().find(|a| a.name == asset).map(|a| a.browser_download_url.clone()))
        .ok_or(UpdateError::NoRelease)
}

/// Whether `published` is a newer engine than `have`. No installed version
/// (nothing there, or a build that does not print [`parse_version_line`]) counts
/// as older: the published engine is the one to get.
pub fn engine_is_newer(published: &str, have: Option<&str>) -> bool {
    let Ok(theirs) = semver::Version::parse(published) else { return false };
    match have.and_then(|v| semver::Version::parse(v).ok()) {
        Some(ours) => theirs > ours,
        None => true,
    }
}

/// Downloads this platform's bundle, checks it against the manifest and
/// unpacks it into a folder of its own; `progress` gets the bytes so far.
pub fn download(sources: &Sources, manifest: &Manifest, progress: &dyn Fn(u64, u64)) -> Result<PathBuf, UpdateError> {
    download_into(sources, manifest, &format!("{}-{}", manifest.version, platform()), progress)
}

/// The engine's bundle. Its folder is named apart from a launcher bundle of
/// the same version, which lands in the same downloads directory.
pub fn download_engine(sources: &Sources, manifest: &Manifest, progress: &dyn Fn(u64, u64)) -> Result<PathBuf, UpdateError> {
    download_into(sources, manifest, &format!("engine-{}-{}", manifest.version, platform()), progress)
}

fn download_into(sources: &Sources, manifest: &Manifest, name: &str, progress: &dyn Fn(u64, u64)) -> Result<PathBuf, UpdateError> {
    let asset = manifest.assets.get(platform()).ok_or(UpdateError::NoAsset(platform()))?;
    if asset.size > BUNDLE_LIMIT {
        return Err(UpdateError::Manifest(format!("a bundle of {} bytes", asset.size)));
    }
    let dir = paths::downloads_dir();
    std::fs::create_dir_all(&dir).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    let archive = dir.join(format!("{name}.zip"));
    let response = get(sources, &asset.url, "application/octet-stream")?;
    let mut reader = response.into_body().into_with_config().limit(asset.size + 1).reader();
    let got = {
        use sha2::{Digest, Sha256};
        let mut file = std::fs::File::create(&archive).map_err(|e| UpdateError::Unpack(e.to_string()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 16];
        let mut total = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| UpdateError::Network(e.to_string()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            std::io::Write::write_all(&mut file, &buf[..n]).map_err(|e| UpdateError::Unpack(e.to_string()))?;
            total += n as u64;
            progress(total, asset.size);
        }
        if total != asset.size {
            let _ = std::fs::remove_file(&archive);
            return Err(UpdateError::Mismatch { expected: format!("{} bytes", asset.size), got: format!("{total} bytes") });
        }
        crate::options::hex(&hasher.finalize())
    };
    if !got.eq_ignore_ascii_case(&asset.sha256) {
        let _ = std::fs::remove_file(&archive);
        return Err(UpdateError::Mismatch { expected: asset.sha256.clone(), got });
    }
    let out = dir.join(name);
    let _ = std::fs::remove_dir_all(&out);
    unpack(&archive, &out)?;
    Ok(out)
}

/// Unpacks a bundle, refusing any entry that would land outside `out`.
pub fn unpack(archive: &Path, out: &Path) -> Result<(), UpdateError> {
    let file = std::fs::File::open(archive).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| UpdateError::Unpack(e.to_string()))?;
        let Some(relative) = entry.enclosed_name() else {
            return Err(UpdateError::Unpack(format!("an entry outside the bundle: {:?}", entry.name())));
        };
        if relative.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(UpdateError::Unpack(format!("an entry outside the bundle: {:?}", entry.name())));
        }
        let target = out.join(relative);
        if entry.is_dir() {
            std::fs::create_dir_all(&target).map_err(|e| UpdateError::Unpack(e.to_string()))?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| UpdateError::Unpack(e.to_string()))?;
        }
        let mut file = std::fs::File::create(&target).map_err(|e| UpdateError::Unpack(e.to_string()))?;
        std::io::copy(&mut entry, &mut file).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    }
    Ok(())
}

/// The launcher's own file name in a bundle.
pub fn launcher_name() -> &'static str {
    if cfg!(windows) { "VI-BR-Launcher.exe" } else { "VI-BR-Launcher" }
}

/// Puts an unpacked bundle in place of the installed one: every file but the
/// launcher is copied over the install folder, then the launcher replaces its
/// own executable. The window then asks to be restarted.
pub fn install(unpacked: &Path, install_dir: &Path) -> Result<(), UpdateError> {
    let own = unpacked.join(launcher_name());
    copy_tree(unpacked, install_dir, &own)?;
    if own.is_file() {
        self_replace::self_replace(&own).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    }
    Ok(())
}

/// The file name of the engine kept beside the new one until that one has started.
pub const PREVIOUS_ENGINE: &str = "victory.exe.old";

/// Where the engine in use came from, so the window can say it and so a file
/// the player picked is not replaced without asking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineOrigin {
    /// Found next to the launcher, or built in the checkout it runs from.
    Beside,
    /// `victory_exe` in the settings: a file the player picked.
    Chosen,
    /// The copy this launcher downloaded into its own data folder.
    Downloaded,
}

pub fn engine_origin(exe: &Path, chosen: Option<&Path>) -> EngineOrigin {
    if same_path(exe, &paths::downloaded_engine()) {
        EngineOrigin::Downloaded
    } else if chosen.is_some_and(|c| same_path(exe, c)) {
        EngineOrigin::Chosen
    } else {
        EngineOrigin::Beside
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return a == b;
    }
    let norm = |p: &Path| p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>();
    norm(a) == norm(b)
}

/// What `victory --version` prints, once it has been read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineVersion {
    pub version: String,
    pub day: Option<String>,
    pub channel: String,
}

impl EngineVersion {
    /// The version, the day when the line had one, and the channel.
    pub fn label(&self) -> String {
        match &self.day {
            Some(day) if !day.is_empty() => format!("{} ({day}) {}", self.version, self.channel),
            _ => format!("{} {}", self.version, self.channel),
        }
    }
}

/// `VIctory <version> (<day>) <channel>`, the day omitted when the build had none.
pub fn parse_version_line(line: &str) -> Option<EngineVersion> {
    let rest = line.trim().strip_prefix("VIctory ")?;
    let (version, rest) = rest.split_once(' ')?;
    if version.is_empty() || !version.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let (day, channel) = if let Some(rest) = rest.strip_prefix('(') {
        let (day, channel) = rest.split_once(") ")?;
        if day.is_empty() {
            return None;
        }
        (Some(day.to_owned()), channel)
    } else {
        (None, rest)
    };
    if channel != "dev" && channel != "stable" {
        return None;
    }
    Some(EngineVersion { version: version.to_owned(), day, channel: channel.to_owned() })
}

#[derive(Serialize, Deserialize)]
struct VersionCache {
    hash: String,
    line: Option<String>,
}

/// The engine's version, from `--version`. The exe's SHA-256 is remembered, so
/// a later open of the same file does not start it again; a new exe is asked once.
pub fn installed_version(exe: &Path) -> Option<EngineVersion> {
    let hash = crate::run::file_sha256(exe).ok()?;
    if let Some(hit) = read_version_cache(&hash) {
        return hit;
    }
    let text = run_version(exe)?;
    // Stored either way, parsed or not, so a build that prints something else
    // is not asked on every open.
    let line = text.lines().map(str::trim).find(|l| !l.is_empty());
    let parsed = line.and_then(parse_version_line);
    write_version_cache(&hash, line);
    parsed
}

fn read_version_cache(hash: &str) -> Option<Option<EngineVersion>> {
    let text = std::fs::read_to_string(version_cache_path()).ok()?;
    let cache: VersionCache = serde_json::from_str(&text).ok()?;
    (cache.hash == hash).then(|| cache.line.as_deref().and_then(parse_version_line))
}

fn write_version_cache(hash: &str, line: Option<&str>) {
    let path = version_cache_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let cache = VersionCache { hash: hash.to_owned(), line: line.map(str::to_owned) };
    if let Ok(text) = serde_json::to_string(&cache) {
        let _ = std::fs::write(path, text);
    }
}

fn version_cache_path() -> PathBuf {
    paths::data_dir().join("engine-version.json")
}

/// Runs `victory.exe --version` and returns what it wrote. Nothing is cached
/// when the process cannot be started, so the next open tries again.
fn run_version(exe: &Path) -> Option<String> {
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--version").stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // No console window of its own: the launcher has none either.
        cmd.creation_flags(0x0800_0000);
    }
    let output = cmd.output().ok()?;
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Puts the bundle's `victory.exe` in place of `current`. The file that was
/// there is renamed to `victory.exe.old` beside it and stays until the new one
/// has been started once ([`retire_previous_engine`]). The shaders and the
/// warm-up are left to the stamp: it is keyed on the exe's hash, so the next
/// Play sees a new exe and prepares them again.
pub fn replace_engine(unpacked: &Path, current: &Path) -> Result<(), UpdateError> {
    let new_exe = find_bundled_exe(unpacked)?;
    if let Some(parent) = current.parent() {
        std::fs::create_dir_all(parent).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    }
    if current.is_file() {
        let old = current.with_file_name(PREVIOUS_ENGINE);
        // One generation only: a previous `.old` is the one before that.
        let _ = std::fs::remove_file(&old);
        std::fs::rename(current, &old).map_err(|e| UpdateError::Unpack(format!("{}: {e}", old.display())))?;
        if let Err(e) = std::fs::copy(&new_exe, current) {
            let _ = std::fs::rename(&old, current);
            return Err(UpdateError::Unpack(format!("{}: {e}", current.display())));
        }
    } else if let Err(e) = std::fs::copy(&new_exe, current) {
        return Err(UpdateError::Unpack(format!("{}: {e}", current.display())));
    }
    Ok(())
}

fn find_bundled_exe(root: &Path) -> Result<PathBuf, UpdateError> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let read = std::fs::read_dir(&dir).map_err(|e| UpdateError::Unpack(e.to_string()))?;
        for entry in read {
            let entry = entry.map_err(|e| UpdateError::Unpack(e.to_string()))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.file_name().is_some_and(|n| n == paths::VICTORY_EXE) {
                return Ok(path);
            }
        }
    }
    Err(UpdateError::Unpack("the bundle has no victory.exe".into()))
}

/// The new engine has started: the previous one, kept beside it, can go.
pub fn retire_previous_engine(current: &Path) {
    let old = current.with_file_name(PREVIOUS_ENGINE);
    if old.is_file() {
        let _ = std::fs::remove_file(old);
    }
}

fn copy_tree(from: &Path, to: &Path, skip: &Path) -> Result<(), UpdateError> {
    std::fs::create_dir_all(to).map_err(|e| UpdateError::Unpack(e.to_string()))?;
    for entry in std::fs::read_dir(from).map_err(|e| UpdateError::Unpack(e.to_string()))? {
        let entry = entry.map_err(|e| UpdateError::Unpack(e.to_string()))?;
        let path = entry.path();
        if path == skip {
            continue;
        }
        let target = to.join(entry.file_name());
        if path.is_dir() {
            copy_tree(&path, &target, skip)?;
        } else {
            std::fs::copy(&path, &target)
                .map_err(|e| UpdateError::Unpack(format!("{}: {e}", target.display())))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn sources(port: u16) -> Sources {
        Sources {
            pages: format!("http://127.0.0.1:{port}/latest.json"),
            releases_api: format!("http://127.0.0.1:{port}/api"),
            hosts: vec!["127.0.0.1".into()],
            allow_http: true,
        }
    }

    #[test]
    fn hosts() {
        let s = Sources::fork();
        assert!(check_host(&s, "https://github.com/edsuuu/VI-BR-PORT/releases/download/v1/a.zip").is_ok());
        assert!(check_host(&s, "https://edsuuu.github.io/VI-BR-PORT/latest.json").is_ok());
        assert!(check_host(&s, "http://github.com/a").is_err());
        assert!(check_host(&s, "https://github.com.evil.example/a").is_err());
        assert!(check_host(&s, "https://user@evil.example/a").is_err());
        assert!(check_host(&s, "https://github.com@evil.example/a").is_err());
    }

    #[test]
    fn unpack_refuses_entries_outside() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("a.zip");
        {
            let mut zip = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
            zip.start_file("../evil.txt", zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(b"x").unwrap();
            zip.finish().unwrap();
        }
        assert!(unpack(&archive, &dir.path().join("out")).is_err());
        assert!(!dir.path().join("evil.txt").exists());
    }

    /// A local server stands in for Pages: the manifest is read, the bundle
    /// downloaded, checked and unpacked; a bundle that does not match is not.
    #[test]
    fn pages_manifest_download_and_check() {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let port = server.server_addr().to_ip().unwrap().port();
        let mut bundle = Vec::new();
        {
            let mut zip = zip::ZipWriter::new(std::io::Cursor::new(&mut bundle));
            zip.start_file("victory/victory.exe", zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(b"MZ build").unwrap();
            zip.finish().unwrap();
        }
        let sha = {
            use sha2::{Digest, Sha256};
            crate::options::hex(&Sha256::digest(&bundle))
        };
        let manifest = |sha: &str| {
            format!(
                r#"{{"format":1,"version":"99.0.0","assets":{{"{}":{{"url":"http://127.0.0.1:{port}/bundle.zip","sha256":"{sha}","size":{}}}}}}}"#,
                platform(),
                bundle.len()
            )
        };
        let good = manifest(&sha);
        let bad = manifest(&"0".repeat(64));
        let body = bundle.clone();
        let handle = std::thread::spawn(move || {
            for (i, request) in server.incoming_requests().take(4).enumerate() {
                let reply = match request.url() {
                    "/latest.json" if i < 2 => tiny_http::Response::from_data(good.clone().into_bytes()),
                    "/latest.json" => tiny_http::Response::from_data(bad.clone().into_bytes()),
                    _ => tiny_http::Response::from_data(body.clone()),
                };
                request.respond(reply).unwrap();
            }
        });
        let s = sources(port);
        let data = tempfile::tempdir().unwrap();
        // SAFETY: only this test reads the variable.
        unsafe { std::env::set_var("VICTORY_LAUNCHER_CONFIG", data.path().join("launcher.json")) };
        let found = check(&s).unwrap().expect("99.0.0 is newer");
        assert_eq!(found.source, "GitHub Pages");
        let out = download(&s, &found.manifest, &|_, _| {}).unwrap();
        assert_eq!(std::fs::read(out.join("victory").join("victory.exe")).unwrap(), b"MZ build");
        let bad = latest(&s).unwrap();
        assert!(matches!(download(&s, &bad.manifest, &|_, _| {}), Err(UpdateError::Mismatch { .. })));
        handle.join().unwrap();
    }

    #[test]
    fn the_version_line_parses_with_and_without_the_day() {
        let full = parse_version_line("VIctory 1.2.3 (2026-11-28) stable").unwrap();
        assert_eq!(full.version, "1.2.3");
        assert_eq!(full.day.as_deref(), Some("2026-11-28"));
        assert_eq!(full.channel, "stable");
        assert_eq!(full.label(), "1.2.3 (2026-11-28) stable");
        let dev = parse_version_line("  VIctory 0.1.0 dev  ").unwrap();
        assert_eq!(dev.day, None);
        assert_eq!(dev.channel, "dev");
        assert!(parse_version_line("victory 0.1.0").is_none());
        assert!(parse_version_line("VIctory 0.1.0 beta").is_none());
        assert!(engine_is_newer("1.2.0", Some("1.1.0")));
        assert!(!engine_is_newer("1.1.0", Some("1.1.0")));
        assert!(engine_is_newer("1.2.0", None));
    }

    #[test]
    fn an_engine_manifest_names_the_zip() {
        let raw = r#"{"format":1,"version":"1.2.0","published":"2026-11-28","notes_url":"https://github.com/edsuuu/VI-BR-PORT/releases/tag/engine-v1.2.0","assets":{"windows-x64":{"url":"https://github.com/edsuuu/VI-BR-PORT/releases/download/engine-v1.2.0/VIctory-1.2.0-windows-x64.zip","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","size":42}}}"#;
        let manifest = parse_manifest(&Sources::fork(), raw).unwrap();
        assert_eq!(manifest.version, "1.2.0");
        assert_eq!(manifest.published.as_deref(), Some("2026-11-28"));
        assert!(manifest.notes_url.unwrap().contains("engine-v1.2.0"));
        assert_eq!(manifest.assets["windows-x64"].size, 42);
        assert!(parse_manifest(&Sources::fork(), r#"{"format":2,"version":"1.0.0","assets":{}}"#).is_err());
    }

    #[test]
    fn the_engine_release_is_not_the_repositories_latest() {
        let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let list = format!(
            r#"[
                {{"tag_name":"v9.0.0","assets":[{{"name":"latest.json","browser_download_url":"https://github.com/edsuuu/VI-BR-PORT/releases/download/v9.0.0/latest.json"}}]}},
                {{"tag_name":"dev-engine-v3.0.0","assets":[{{"name":"engine-dev.json","browser_download_url":"https://github.com/edsuuu/VI-BR-PORT/releases/download/dev-engine-v3.0.0/engine-dev.json"}}]}},
                {{"tag_name":"engine-v1.2.0","assets":[{{"name":"engine.json","browser_download_url":"https://github.com/edsuuu/VI-BR-PORT/releases/download/engine-v1.2.0/engine.json"}},{{"name":"VIctory-1.2.0-windows-x64.zip","browser_download_url":"https://github.com/x","sha256":"{sha}"}}]}}
            ]"#
        );
        assert!(release_manifest_url(&list, "engine.json", "engine-v").unwrap().contains("engine-v1.2.0"));
        assert!(release_manifest_url(&list, "engine-dev.json", "dev-engine-v").unwrap().contains("dev-engine-v3.0.0"));
        assert!(release_manifest_url(&list, "engine.json", "dev-engine-v").is_err());
    }

    #[test]
    fn replacing_the_engine_keeps_the_old_one_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let current = dir.path().join("victory.exe");
        std::fs::write(&current, b"old").unwrap();
        let unpacked = dir.path().join("unpacked");
        std::fs::create_dir_all(unpacked.join("bundle")).unwrap();
        std::fs::write(unpacked.join("bundle").join("victory.exe"), b"new").unwrap();
        std::fs::write(unpacked.join("LICENSE"), b"license").unwrap();
        replace_engine(&unpacked, &current).unwrap();
        assert_eq!(std::fs::read(&current).unwrap(), b"new");
        assert_eq!(std::fs::read(dir.path().join("victory.exe.old")).unwrap(), b"old");
        retire_previous_engine(&current);
        assert!(!dir.path().join("victory.exe.old").exists());
        assert_eq!(std::fs::read(&current).unwrap(), b"new");
    }
}
