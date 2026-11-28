//! The machine the stats panel names: the processor, the memory it has and
//! what the game takes of the processor (the card is named by the host's
//! adapter, [`super::Host::adapter_name`]).

use std::sync::OnceLock;
use std::time::Instant;

/// The processor's name, as Windows gives it (`ProcessorNameString` of the
/// first processor), spaces run together; empty when it cannot be read.
pub(super) fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
        let key: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0".encode_utf16().collect();
        let value: Vec<u16> = "ProcessorNameString\0".encode_utf16().collect();
        let mut text = [0u16; 128];
        let mut bytes = (text.len() * 2) as u32;
        // SAFETY: NUL-ended names and a buffer of the size given.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                value.as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                text.as_mut_ptr().cast(),
                &mut bytes,
            )
        };
        if status != 0 {
            return String::new();
        }
        let len = text.iter().position(|&c| c == 0).unwrap_or(text.len());
        String::from_utf16_lossy(&text[..len]).split_whitespace().collect::<Vec<_>>().join(" ")
    })
}

/// The machine's memory in bytes.
pub(super) fn total_memory() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure to fill.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return 0;
    }
    status.ullTotalPhys
}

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

/// `text` cut to `width` characters.
pub(super) fn fit(text: &str, width: usize) -> String {
    text.chars().take(width).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_is_read() {
        assert!(total_memory() > 0);
        assert!(threads() >= 1);
        let (working, private) = process_memory();
        assert!(working > 0 && private > 0);
        let mut cpu = CpuUse::new();
        assert_eq!(cpu.percent(), 0.0);
        let p = cpu.percent();
        assert!((0.0..=100.0).contains(&p));
        assert_eq!(fit("NVIDIA GeForce RTX 4060 Ti", 10), "NVIDIA GeF");
    }
}
