//! `VICTORY_RING_WRITE_TRACE=<rva>` checks writes into the title's command
//! memory ring. Its recycled blocks keep a list of allocator records that
//! the title walks at `+0x4e9b4b2`. The tail can also hold ordinary data when
//! the list is empty, so the check follows the affected block's live list.

use std::sync::OnceLock;

const RECORD: usize = 0x18;
const BLOCK: usize = 0x20000;
const DESCRIPTOR: usize = 0x58;
const HEAD: usize = 0x48;

static GLOBALS: OnceLock<usize> = OnceLock::new();
static RING: OnceLock<Ring> = OnceLock::new();

/// The main image can be relocated. Only an explicit RVA enables the
/// reads of the allocator's globals in that image.
pub fn title_image(base: usize) {
    let Ok(value) = std::env::var("VICTORY_RING_WRITE_TRACE") else {
        return;
    };
    let value = value.trim().trim_start_matches("0x");
    if let Some(globals) = usize::from_str_radix(value, 16)
        .ok()
        .filter(|&rva| rva != 0)
        .and_then(|rva| base.checked_add(rva))
    {
        let _ = GLOBALS.set(globals);
    }
}

struct Ring {
    base: usize,
    end: usize,
    descriptors: usize,
}

fn read(at: usize) -> Option<usize> {
    let mut bytes = [0; 8];
    crate::host::read_into(at as *const u8, &mut bytes).then(|| usize::from_le_bytes(bytes))
}

fn ring() -> Option<&'static Ring> {
    if let Some(ring) = RING.get() {
        return Some(ring);
    }
    let globals = *GLOBALS.get()?;
    let base = read(globals)?;
    let descriptors = read(globals.checked_add(8)?)?;
    let shape = read(globals.checked_add(16)?)?;
    let (blocks, size) = (shape & u32::MAX as usize, shape >> 32);
    if base == 0
        || descriptors == 0
        || !base.is_multiple_of(64 << 10)
        || size != BLOCK
        || !(1..=65536).contains(&blocks)
    {
        return None;
    }
    let end = base.checked_add(blocks * BLOCK)?;
    descriptors.checked_add(blocks * DESCRIPTOR)?;
    Some(RING.get_or_init(|| {
        tracing::info!(
            base = format_args!("{base:#x}"),
            blocks,
            descriptors = format_args!("{descriptors:#x}"),
            "watching writes into the title's ring (VICTORY_RING_WRITE_TRACE)"
        );
        Ring {
            base,
            end,
            descriptors,
        }
    }))
}

/// A write whose proposed bytes turn a live record's object or next link
/// into an implausible value. Checked again after the write so a failed
/// copy or a record removed from its list does not get the blame.
pub(crate) struct Change {
    path: &'static str,
    incoming: usize,
    record: usize,
    field: usize,
    old: usize,
    new: usize,
}

impl Drop for Change {
    fn drop(&mut self) {
        if read(self.incoming) == Some(self.record) && read(self.field) == Some(self.new) {
            tracing::warn!(
                path = self.path,
                record = format_args!("{:#x}", self.record),
                field = format_args!("{:#x}", self.field),
                old = format_args!("{:#018x}", self.old),
                new = format_args!("{:#018x}", self.new),
                "a write changed a live ring record's pointer (VICTORY_RING_WRITE_TRACE)"
            );
        }
    }
}

/// Checks just the live records in the blocks `[at, at + len)` touches.
/// `after` receives a pointer's original bytes and the subset of it the
/// writer covers. It applies precisely the bytes this writer would put.
pub(crate) fn before(
    path: &'static str,
    at: usize,
    len: usize,
    mut after: impl FnMut(usize, &mut [u8]),
) -> Option<Change> {
    let ring = ring()?;
    let (from, to) = (at.max(ring.base), at.saturating_add(len).min(ring.end));
    if from >= to {
        return None;
    }
    let link = |to: usize| {
        to == 0 || (ring.base..=ring.end - RECORD).contains(&to) && to.is_multiple_of(8)
    };
    // The command allocator wrappers live in a pool in the descriptors'
    // 4 GiB, with a nonzero offset (a zero low word led to the null vtable).
    let object =
        |to: usize| to >> 32 == ring.descriptors >> 32 && to as u32 != 0 && to.is_multiple_of(8);
    for block in (from - ring.base) / BLOCK..=(to - 1 - ring.base) / BLOCK {
        let mut incoming = ring.descriptors + block * DESCRIPTOR + HEAD;
        for _ in 0..64 {
            let Some(record) = read(incoming).filter(|&p| p != 0 && link(p)) else {
                break;
            };
            let Some(next) = read(record) else { break };
            for (field, valid) in [(record, link(next)), (record + 8, true)] {
                let (lo, hi) = (field.max(from), (field + 8).min(to));
                if lo >= hi || !valid {
                    continue;
                }
                let is_link = field == record;
                let Some(old) = (if is_link {
                    Some(next)
                } else {
                    read(field).filter(|&p| object(p))
                }) else {
                    continue;
                };
                let mut bytes = old.to_le_bytes();
                after(lo - at, &mut bytes[lo - field..hi - field]);
                let new = usize::from_le_bytes(bytes);
                if (is_link && !link(new)) || (!is_link && !object(new)) {
                    return Some(Change {
                        path,
                        incoming,
                        record,
                        field,
                        old,
                        new,
                    });
                }
            }
            incoming = record;
        }
    }
    None
}

/// A copy's source can be title memory whose pages are absent. Keep the
/// original pointer if the bytes to be copied could not be read.
pub(crate) fn before_copy(
    path: &'static str,
    at: usize,
    source: *const u8,
    len: usize,
) -> Option<Change> {
    before(path, at, len, |offset, bytes| {
        let mut sample = [0u8; 8];
        let sample = &mut sample[..bytes.len()];
        if crate::host::read_into(source.wrapping_add(offset), sample) {
            bytes.copy_from_slice(sample);
        }
    })
}
