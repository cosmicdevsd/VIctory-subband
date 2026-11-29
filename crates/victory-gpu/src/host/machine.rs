//! What the stats panel says of the game's process: its memory and its
//! share of the processor.

use std::time::Instant;

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
pub(super) fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The processor's logical threads.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// What the game took of the whole processor since the last call, in per
/// cent of all its threads (the first call: since the process started).
pub(super) struct CpuUse {
    last: Option<(Instant, u64)>,
}

impl CpuUse {
    pub(super) fn new() -> CpuUse {
        CpuUse { last: None }
    }

    pub(super) fn percent(&mut self) -> f64 {
        let now = Instant::now();
        let busy = process_cpu_100ns();
        let out = match self.last {
            Some((at, was)) if now > at => {
                let wall = (now - at).as_secs_f64() * threads() as f64;
                (busy.saturating_sub(was) as f64 / 1e7 / wall * 100.0).clamp(0.0, 100.0)
            }
            _ => 0.0,
        };
        self.last = Some((now, busy));
        out
    }
}

/// The process's kernel and user time, in 100 ns.
fn process_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own process and four structures to fill.
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut kernel, &mut user) } == 0 {
        return 0;
    }
    let time = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    time(kernel) + time(user)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_is_read() {
        assert!(threads() >= 1);
        let (working, private) = process_memory();
        assert!(working > 0 && private > 0);
        let mut cpu = CpuUse::new();
        assert_eq!(cpu.percent(), 0.0);
        let p = cpu.percent();
        assert!((0.0..=100.0).contains(&p));
    }
}
