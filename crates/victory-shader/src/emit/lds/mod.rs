//! Static LDS alias and hazard analysis for splitting a 64-lane compute group
//! across two 32-lane host waves when per-lane branches keep barriers out of
//! the region.
//!
//! Off by default (`VICTORY_LDS_ANALYZE=1` turns it on; otherwise lowering keeps
//! `lds_meetings` so existing translations stay byte-identical). When enabled,
//! each `!all` connected region is accepted only when every LDS access inside it
//! is proven hazard-free across lanes and host halves:
//! - read-only regions (no writes and no atomics);
//! - **Refinement A (disjoint byte ranges)**: every access resolves to a
//!   constant offset on one group-uniform base with non-wrapping bounds, no
//!   atomics, group-uniform write data (so the surviving value never depends on
//!   which host half writes last), and no RAW, WAR, or WAW byte overlap;
//! - **Refinement B (lane-private addresses)**: every writing or atomic cluster
//!   resolves to exclusive per-thread slots across all active group dimensions
//!   (`base + linear(tid) + off`) with non-overlapping cross-cluster footprints.
//!
//! Setting `VICTORY_LDS_WRITE_ONLY_OK=1` on a 32-lane host opts back into the
//! legacy write-only shortcut for `!all` regions without plain `ds_read*`
//! (allowing unresolved writes, shared-base writes, and non-plain-read atomics).

mod addr;
mod disjoint;
mod lane_private;
mod region;
mod sym;
mod uniform;

#[cfg(test)]
mod tests;

use crate::ir::Value;
#[cfg(test)]
use crate::{io::Io, ir::Program, native::ComputeIo, resource::Resources, structure::Structured};

pub(super) use region::analyze;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Read,
    Write,
    Rmw,
}

#[derive(Debug, Clone)]
struct Access {
    kind: Kind,
    width: u64,
    expr: Option<ResolvedAddr>,
    /// True when the stored value is provably group-uniform (always true for reads/RMWs).
    uniform_data: bool,
}

#[derive(Debug, Clone)]
struct ResolvedAddr {
    uniforms: Vec<(Value, u32)>,
    uniform_tz: u32,
    tid: [u64; 3],
    console_lane: u64,
    off: u64,
}

/// Reason a `!all` LDS region cannot be proven safe for native Wave32 execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Refusal {
    /// Divergent `s_barrier` inside a `!all` region.
    DivergentBarrier,
    /// Unhandled or non-addressable DS opcode inside a `!all` region.
    UnknownDs,
    /// Shared/unproven LDS atomic with no plain `ds_read*` in the `!all` region.
    AtomicWithoutPlainRead,
    /// Mixed plain LDS read (`ds_read*`) and write/atomic in one `!all` region.
    ReadWriteOverlap,
    /// Two plain LDS writes provably overlapping on a shared uniform base in one `!all` region.
    WriteWriteOverlap,
    /// Shared or unresolved plain LDS write inside a cyclic `!all` region.
    CyclicSharedWrite,
    /// Write-only region whose writes are not proven disjoint (with uniform data) or lane-private.
    UnresolvedWrite,
}

#[cfg(test)]
thread_local! {
    static TEST_LDS_ANALYZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_LDS_WRITE_ONLY_OK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Opt-in switch (`VICTORY_LDS_ANALYZE=1`) enabling static LDS alias and
/// lane-privacy analysis in place of `lds_meetings`. Off by default so existing
/// translations stay unchanged unless requested.
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_ANALYZE.get() {
        return on;
    }
    std::env::var_os("VICTORY_LDS_ANALYZE").is_some_and(|v| v == "1")
}

#[cfg(test)]
pub(super) fn with_lds_analyze<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_LDS_ANALYZE.replace(Some(on));
    let out = f();
    TEST_LDS_ANALYZE.set(prev);
    out
}

#[cfg(test)]
pub(super) fn with_lds_write_only_ok<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_LDS_WRITE_ONLY_OK.replace(Some(on));
    let out = f();
    TEST_LDS_WRITE_ONLY_OK.set(prev);
    out
}

/// Opt-in 32-lane host compatibility switch (`VICTORY_LDS_WRITE_ONLY_OK=1`) that restores the
/// legacy write-only shortcut for `!all` regions with no plain `ds_read*` (including non-plain-read
/// LDS atomics and unresolved or shared-base write-only regions). Always disabled on non-32-lane hosts.
fn lds_write_only_ok() -> bool {
    if super::lower::host_max_wave() != 32 {
        return false;
    }
    #[cfg(test)]
    if let Some(enabled) = TEST_LDS_WRITE_ONLY_OK.get() {
        return enabled;
    }
    std::env::var_os("VICTORY_LDS_WRITE_ONLY_OK").is_some_and(|v| v == "1")
}

/// Computes per-block `(meet_before, meet_before_exit)` barrier placements for LDS regions in a
/// `WaveSize(64)` shader lowered to 32-lane waves, or `None` if any `!all` region may have an
/// inter-half LDS hazard.
#[cfg(test)]
pub(super) fn meetings(
    p: &Program,
    st: &Structured,
    io: &Io,
    res: &Resources,
    cs: ComputeIo,
    all: &[bool],
) -> Option<Vec<(bool, bool)>> {
    analyze(p, st, io, res, cs, all).ok()
}
