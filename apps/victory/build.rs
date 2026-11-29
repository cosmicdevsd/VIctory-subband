//! `version_line` reads `VI_CHANNEL` and `VI_BUILD_DATE` (the release workflow
//! sets both). Cargo only rebuilds when a build script asks it to.

fn main() {
    println!("cargo:rerun-if-env-changed=VI_CHANNEL");
    println!("cargo:rerun-if-env-changed=VI_BUILD_DATE");
}
