//! The Series build's render ceiling and simulation step are independent.
//! The disassembly recorded in 45f625037 and 9e710ab58 shows two reads of
//! the graphics setting that feed the QPC render limiter at +0x120530.
//! A third read at +0x2241fdb feeds the simulation timers at +0x2226040.
//! They clamp the QPC delta to between 1/rate and 1/15 s. At 30, a shorter
//! render interval alone therefore moves game time too far on every frame.

use anyhow::{Result, ensure};
use victory_loader::LoadedImage;

use super::Patch;

struct Site {
    rva: usize,
    len: usize,
    hash: &'static str,
}

// The checked windows from 9e710ab58 (Series build 1.0.2.1). Keeping the
// hashes also checks that the simulation jump still lands on vcvtsi2ss.
const SITES: [Site; 3] = [
    Site {
        rva: 0x1e0fc62,
        len: 56,
        hash: "cd1788fdbef9991dd4f69d96f68c438bd9b739b149e532c4839db140f95ad6e7",
    },
    Site {
        rva: 0x224359a,
        len: 58,
        hash: "dbf806417dd47b8d671825844b93516843e04d5c43cc3bc157cd473d9b905e50",
    },
    Site {
        rva: 0x2241fdb,
        len: 25,
        hash: "8f23569c5501b2bf3c68aab953ce563647a47e6d2c872e4273b51a9d7f2365f1",
    },
];

/// The shortest simulation step the title accepts is 1 ms. Use it
/// independently of the cap so normal variations in render time do not
/// make the simulation go faster than the wall clock.
const SIM_RATE: u32 = 1_000;

fn render_rate(interval_us: u64) -> u32 {
    // The HLE clock has finer resolution than the title's integer rate
    // and millisecond limiter. The title's 1000 is its no-limit setting.
    let interval_us = interval_us.clamp(1_000, 1_000_000);
    ((1_000_000 + interval_us / 2) / interval_us) as u32
}

fn load(rate: u32, tail: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0xb8]; // mov eax, rate
    bytes.extend(rate.to_le_bytes());
    bytes.extend(tail);
    bytes
}

impl Site {
    fn matches(&self, image: &LoadedImage) -> bool {
        const READ_EXECUTE: u32 = 0x6000_0000;
        const DISCARDABLE: u32 = 0x0200_0000;
        let end = self.rva + self.len;
        if end > image.info().size_of_image as usize
            || !image.info().sections.iter().any(|section| {
                let start = section.rva as usize;
                section.characteristics & (READ_EXECUTE | DISCARDABLE) == READ_EXECUTE
                    && self.rva >= start
                    && end - start <= section.virtual_size as usize
            })
        {
            return false;
        }
        // SAFETY: the window is in a readable, mapped executable section
        // and no title code has run.
        let bytes =
            unsafe { std::slice::from_raw_parts((image.base() + self.rva) as *const u8, self.len) };
        blake3::hash(bytes).to_hex().as_str() == self.hash
    }
}

/// Apply all three sites before the title starts. A clock-only override can
/// speed up simulation on an unrecognized build, so refuse this mode if a
/// site differs or a write fails, before any patched code can run.
pub(crate) fn apply(image: &LoadedImage, interval_us: u64) -> Result<()> {
    for site in &SITES {
        ensure!(
            site.matches(image),
            "VICTORY_FRAME_TIMING: unsupported frame timing code at title+{:#x}",
            site.rva
        );
    }
    let rate = render_rate(interval_us);
    let code = [
        load(rate, &[0x90]),
        load(rate, &[0x90]),
        load(SIM_RATE, &[0xeb, 0x0d]),
    ];
    for (site, bytes) in SITES.iter().zip(code) {
        ensure!(
            Patch {
                what: "frame timing".into(),
                rva: site.rva,
                bytes,
            }
            .write(image)?,
            "VICTORY_FRAME_TIMING: could not patch all title timers"
        );
    }
    eprintln!(
        "VIctory: title frame timing set to {rate} fps with a {} us minimum simulation step",
        1_000_000 / SIM_RATE
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_ceiling_does_not_lower_the_hle_cap() {
        assert_eq!(render_rate(0), 1_000);
        assert_eq!(render_rate(1_000), 1_000);
        assert_eq!(render_rate(8_333), 120);
        assert_eq!(render_rate(16_667), 60);
        assert_eq!(render_rate(u64::MAX), 1);
    }

    #[test]
    fn simulation_uses_elapsed_time_at_the_requested_rates() {
        let step = |dt: f64| dt.clamp(1.0 / f64::from(SIM_RATE), 1.0 / 15.0);
        for interval in [0.008_333, 0.014_286, 0.016_667, 0.033_333, 0.05] {
            assert_eq!(step(interval), interval);
        }
        assert_eq!(step(0.000_5), 0.001);
        assert_eq!(step(0.1), 1.0 / 15.0);
        let sim = load(SIM_RATE, &[0xeb, 0x0d]);
        assert_eq!(&sim[1..5], &SIM_RATE.to_le_bytes());
        assert_eq!(sim.len() + usize::from(sim[6]), 20);
    }
}
