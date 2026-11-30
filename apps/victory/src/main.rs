//! `victory`: the command-line front end (the code is in the library, so that
//! the launcher's executable can hold the same engine).
//!
//! XSEmu Launcher reads this file when a custom runner is added, to learn
//! which pre-cache command the CLI has. This one has the translate form:
//! `Translate { paths, pipelines, jobs, cache }` in lib.rs, run as
//! `translate --cache --pipelines --jobs N <game dir>` (every shader into the
//! cache, then the recorded pipelines into the driver's cache).

fn main() -> anyhow::Result<()> {
    victory_app::main()
}
