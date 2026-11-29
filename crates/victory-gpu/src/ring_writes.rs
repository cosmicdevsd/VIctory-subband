//! `VICTORY_RING_WRITE_TRACE=<rva>` checks writes of ours into the title's
//! command memory ring. Each block of 128 KiB keeps a list of records of 24
//! bytes (next, command allocator wrapper, count), the last one at the
//! block's end; when the title takes the block again it walks them
//! (`title+0x4e9b4b2`) and resets each wrapper (`title+0x4e9b54a`, then
//! its interface at `+0x4e9b578`). A record whose next or wrapper stopped
//! being a pointer is the crash at those addresses. `<rva>` is that of the
//! allocator's globals: the ring's base, its block descriptors (0x58 bytes
//! each, the list's head at `+0x48`) and the blocks' count and size; `75df1b8`
//! in the build the crashes came from. The tail can also hold ordinary data
//! when the list is empty, so the check follows the affected block's live
//! list. Off: one `OnceLock` read per write.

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

impl Ring {
    /// A record's next link: none, or a record inside the ring.
    fn link(&self, to: usize) -> bool {
        to == 0 || (self.base..=self.end - RECORD).contains(&to) && to.is_multiple_of(8)
    }

    /// A record's object: the command allocator wrappers live in a pool in
    /// the descriptors' 4 GiB, at a nonzero offset (a zero low word led to
    /// the null vtable).
    fn object(&self, to: usize) -> bool {
        to >> 32 == self.descriptors >> 32 && to as u32 != 0 && to.is_multiple_of(8)
    }
}

/// Calls `f(incoming, record, next, object)` for each record in the live list
/// of `block` whose next link is a pointer (the title walks a list until a
/// null next); at most 64.
fn walk(ring: &Ring, block: usize, mut f: impl FnMut(usize, usize, usize, usize)) {
    let mut incoming = ring.descriptors + block * DESCRIPTOR + HEAD;
    for _ in 0..64 {
        let Some(record) = read(incoming).filter(|&p| p != 0 && ring.link(p)) else {
            return;
        };
        let (Some(next), Some(object)) = (read(record), read(record + 8)) else {
            return;
        };
        if !ring.link(next) {
            return;
        }
        f(incoming, record, next, object);
        incoming = record;
    }
}

/// Checks just the live records in the blocks `[at, at + len)` touches.
/// `after` receives a pointer's original bytes and the subset of it the
/// writer covers. It applies precisely the bytes this writer would put.
pub(crate) fn before(
    path: &'static str,
    at: usize,
    len: usize,
    after: impl FnMut(usize, &mut [u8]),
) -> Option<Change> {
    before_in(ring()?, path, at, len, after)
}

fn before_in(
    ring: &Ring,
    path: &'static str,
    at: usize,
    len: usize,
    mut after: impl FnMut(usize, &mut [u8]),
) -> Option<Change> {
    let (from, to) = (at.max(ring.base), at.saturating_add(len).min(ring.end));
    if from >= to {
        return None;
    }
    let mut change = None;
    for block in (from - ring.base) / BLOCK..=(to - 1 - ring.base) / BLOCK {
        walk(ring, block, |incoming, record, next, object| {
            for (field, old) in [(record, next), (record + 8, object)] {
                let (lo, hi) = (field.max(from), (field + 8).min(to));
                let is_link = field == record;
                // (An object already broken is not this writer's doing.)
                if change.is_some() || lo >= hi || !is_link && !ring.object(old) {
                    continue;
                }
                let mut bytes = old.to_le_bytes();
                after(lo - at, &mut bytes[lo - field..hi - field]);
                let new = usize::from_le_bytes(bytes);
                if !(if is_link { ring.link(new) } else { ring.object(new) }) {
                    change = Some(Change {
                        path,
                        incoming,
                        record,
                        field,
                        old,
                        new,
                    });
                }
            }
        });
        if change.is_some() {
            break;
        }
    }
    change
}

/// The live records of the blocks a write is about to reach, looked at again
/// when it is dropped: one whose object or next link was a pointer before
/// and is none after, still in its list, is logged with the writer's name.
/// For writers whose bytes are not known before they land (DirectStorage
/// decodes into physical pages through a view of ours, which no watch of the
/// title's addresses sees).
pub struct Looked {
    ring: &'static Ring,
    path: &'static str,
    /// Incoming link, record, next, object.
    records: Vec<(usize, usize, usize, usize)>,
}

/// [`Looked`] for the title ranges `(address, bytes)` that `ranges` gives
/// (asked only with the switch on); `None` while it is off or no range
/// reaches the ring.
pub fn look(path: &'static str, ranges: impl FnOnce() -> Vec<(usize, usize)>) -> Option<Looked> {
    look_in(ring()?, path, ranges())
}

fn look_in(ring: &'static Ring, path: &'static str, ranges: Vec<(usize, usize)>) -> Option<Looked> {
    let mut records = Vec::new();
    for (at, len) in ranges {
        let (from, to) = (at.max(ring.base), at.saturating_add(len).min(ring.end));
        if from >= to {
            continue;
        }
        for block in (from - ring.base) / BLOCK..=(to - 1 - ring.base) / BLOCK {
            walk(ring, block, |incoming, record, next, object| {
                if !records.iter().any(|r: &(usize, usize, usize, usize)| r.1 == record) {
                    records.push((incoming, record, next, object));
                }
            });
        }
    }
    (!records.is_empty()).then_some(Looked { ring, path, records })
}

impl Looked {
    /// The pointers broken since: (record, field, before, now).
    fn broken(&self) -> Vec<(usize, usize, usize, usize)> {
        let ring = self.ring;
        let mut out = Vec::new();
        for &(incoming, record, next, object) in &self.records {
            if read(incoming) != Some(record) {
                // The title took the record out of its list meanwhile.
                continue;
            }
            let fields: [(usize, usize, fn(&Ring, usize) -> bool); 2] =
                [(record, next, Ring::link), (record + 8, object, Ring::object)];
            for (field, old, valid) in fields {
                if let Some(new) = read(field).filter(|&new| new != old && valid(ring, old) && !valid(ring, new)) {
                    out.push((record, field, old, new));
                }
            }
        }
        out
    }
}

impl Drop for Looked {
    fn drop(&mut self) {
        for (record, field, old, new) in self.broken() {
            tracing::warn!(
                path = self.path,
                record = format_args!("{record:#x}"),
                field = format_args!("{field:#x}"),
                old = format_args!("{old:#018x}"),
                new = format_args!("{new:#018x}"),
                "a write changed a live ring record's pointer (VICTORY_RING_WRITE_TRACE)"
            );
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// One block whose live list holds a record in its middle and then the
    /// one at its end, both naming a wrapper beside the block descriptors.
    struct Fixture {
        ring: &'static Ring,
        block: Vec<u64>,
        middle: usize,
        tail: usize,
        object: usize,
    }

    fn fixture() -> Fixture {
        let mut block = vec![0u64; BLOCK / 8];
        // A descriptor, then a wrapper of 0x30 bytes in the same 4 GiB.
        let descriptors: &'static mut [u64] = Vec::leak(vec![0u64; (DESCRIPTOR + 0x30) / 8]);
        let base = block.as_ptr() as usize;
        let at = descriptors.as_ptr() as usize;
        let object = at + DESCRIPTOR;
        let (middle, tail) = (base + 0x100, base + BLOCK - RECORD);
        for (record, next, count) in [(middle, tail, 3), (tail, 0, 5)] {
            let i = (record - base) / 8;
            block[i..i + 3].copy_from_slice(&[next as u64, object as u64, count]);
        }
        descriptors[HEAD / 8] = middle as u64;
        let ring = Box::leak(Box::new(Ring {
            base,
            end: base + BLOCK,
            descriptors: at,
        }));
        Fixture {
            ring,
            block,
            middle,
            tail,
            object,
        }
    }

    /// The bytes of `value` a writer covering `bytes` puts.
    fn with(value: usize) -> impl FnMut(usize, &mut [u8]) {
        move |_, bytes| {
            let len = bytes.len();
            bytes.copy_from_slice(&value.to_le_bytes()[..len]);
        }
    }

    /// A write that would put another value over a record's pointer is told
    /// apart from one that leaves it a pointer, and from one beside it.
    #[test]
    fn a_write_breaking_a_live_record_is_named() {
        let f = fixture();
        let bad = f.object & 0xffff_ffff | 1 << 32;
        let change = before_in(f.ring, "test", f.tail + 8, 8, with(bad)).expect("the wrapper's high dword changed");
        assert_eq!((change.record, change.field, change.old, change.new), (f.tail, f.tail + 8, f.object, bad));
        // (Not written: its drop has nothing to say.)
        drop(change);
        assert!(before_in(f.ring, "test", f.tail + 8, 8, with(f.object + 0x30)).is_none(), "another wrapper");
        assert!(before_in(f.ring, "test", f.ring.base + 0x1000, 64, with(usize::MAX)).is_none(), "beside");
        let next = before_in(f.ring, "test", f.middle, 8, with(usize::MAX)).expect("the next link");
        assert_eq!(next.field, f.middle);
        drop(next);
        // Four bytes of the high dword only, as the crashes' records had.
        let high = before_in(f.ring, "test", f.tail + 12, 4, with(1));
        assert_eq!(high.as_ref().map(|c| c.new), Some(bad));
        drop(high);
        drop(f.block);
    }

    /// A look before a write whose bytes are not known names what it broke.
    #[test]
    fn a_look_names_what_a_write_broke() {
        let mut f = fixture();
        let looked = look_in(f.ring, "test", vec![(f.ring.base, BLOCK)]).expect("records there");
        assert_eq!(looked.records.len(), 2);
        assert!(looked.broken().is_empty());
        let i = (f.tail + 8 - f.ring.base) / 8;
        f.block[i] = (f.object as u64) & 0xffff_ffff | 1 << 32;
        assert_eq!(looked.broken(), vec![(f.tail, f.tail + 8, f.object, f.block[i] as usize)]);
        // A record the title took out of its list meanwhile is not blamed.
        f.block[(f.middle - f.ring.base) / 8] = 0;
        assert!(looked.broken().is_empty());
        let head = (f.ring.descriptors + HEAD) as *mut u64;
        // SAFETY: the fixture's descriptor, leaked.
        unsafe { head.write(0) };
        assert!(look_in(f.ring, "test", vec![(f.ring.base, BLOCK)]).is_none(), "an empty list");
        drop(looked);
    }
}
