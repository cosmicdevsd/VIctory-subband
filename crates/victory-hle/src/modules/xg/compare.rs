//! Compare the title-facing XG layout with an installed Scarlett GDK.
//! Set `VICTORY_XG_DLL` to the DLL's path and run
//! `cargo test -p victory-hle --lib compare_gdk_layouts -- --ignored --nocapture`.
//! With `VICTORY_XG_GDK_LAYOUT=1` the comparison exercises the corrected
//! HLE layout fields.

use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

use super::*;
use crate::modules::kernel::{FreeLibrary, GetProcAddress, LoadLibraryA};
use crate::{HleResolver, HostPolicy};

/// The row-major layout value (`LayoutKind::RowMajor`).
const ROW_MAJOR: u32 = 1;

type Create = unsafe extern "system" fn(*const ResourceDesc, *mut *mut c_void) -> HRESULT;

/// The leading slots of the SDK's texture address computer. The pointer
/// belongs to the DLL and must be released through that same vtable.
#[repr(C)]
struct NativeVtable {
    add_ref: usize,
    release: unsafe extern "system" fn(*mut NativeComputer) -> u32,
    layout: unsafe extern "system" fn(*mut NativeComputer, *mut LayoutOut) -> HRESULT,
    size: usize,
    alignment: usize,
    mip_offset: unsafe extern "system" fn(*mut NativeComputer, u32, u32) -> u64,
    element_offset: unsafe extern "system" fn(
        *mut NativeComputer,
        u32,
        u32,
        u64,
        u32,
        u32,
        u32,
        *mut u32,
    ) -> u64,
}

#[repr(C)]
struct NativeComputer {
    vtable: *const NativeVtable,
}

struct Object(NonNull<NativeComputer>);

impl Object {
    fn vtable(&self) -> &NativeVtable {
        // SAFETY: a successful create returns an object with the SDK vtable.
        unsafe { &*self.0.as_ref().vtable }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: a successful create gave us one reference.
        unsafe { (self.vtable().release)(self.0.as_ptr()) };
    }
}

struct HleObject(NonNull<Computer>);

impl Drop for HleObject {
    fn drop(&mut self) {
        release(self.0.as_ptr());
    }
}

fn cases() -> Vec<ResourceDesc> {
    let base = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 257,
        height: 129,
        depth_or_array: 1,
        mips: 9,
        format: 28,
        samples: 1,
        quality: 0,
        layout: SWIZZLED | Swizzle::SW_4KB_S.0,
        flags: 0,
    };
    let mut cases = Vec::new();
    // Uncompressed 8/16/32/64/128-bit formats, BC1/3/4/5/6H/7, and
    // the small and large tiled layouts used by the title.
    for format in [61, 56, 28, 10, 2, 71, 77, 80, 83, 95, 98] {
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_64KB_S_T,
            Swizzle::SW_64KB_D_T,
            Swizzle::SW_4KB_S_X,
            Swizzle::SW_4KB_D_X,
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
        ] {
            cases.push(ResourceDesc {
                format,
                layout: SWIZZLED | swizzle.0,
                ..base
            });
        }
    }
    for layout in [
        ROW_MAJOR,
        SWIZZLED | Swizzle::SW_4KB_S.0,
        SWIZZLED | Swizzle::SW_64KB_D.0,
    ] {
        for (width, height, mips, depth_or_array) in [
            (1, 1, 1, 1),
            (128, 4, 1, 1),
            (15, 7, 4, 6),
            (64, 64, 7, 3),
            (1920, 1080, 1, 1),
            (1919, 1079, 0, 2),
            (4096, 2048, 13, 1),
        ] {
            cases.push(ResourceDesc {
                width,
                height,
                mips,
                depth_or_array,
                layout,
                ..base
            });
        }
    }
    for width in [1, 127, 1024] {
        cases.push(ResourceDesc {
            dimension: TEXTURE_1D,
            width,
            height: 1,
            mips: 0,
            depth_or_array: 4,
            layout: ROW_MAJOR,
            ..base
        });
    }
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_64KB_R_X,
    ] {
        for (width, height, depth_or_array, mips) in
            [(9, 7, 5, 1), (31, 19, 11, 5), (64, 32, 33, 7)]
        {
            cases.push(ResourceDesc {
                dimension: TEXTURE_3D,
                width,
                height,
                depth_or_array,
                mips,
                layout: SWIZZLED | swizzle.0,
                ..base
            });
        }
    }
    for (format, flags, swizzle) in [
        (28, ALLOW_RENDER_TARGET, Swizzle::SW_4KB_R_X),
        (28, 0, Swizzle::SW_4KB_R_X),
        (10, ALLOW_RENDER_TARGET, Swizzle::SW_64KB_R_X),
        (40, ALLOW_DEPTH_STENCIL, Swizzle::SW_64KB_Z_X),
        (55, ALLOW_DEPTH_STENCIL, Swizzle::SW_64KB_Z_X),
        (20, ALLOW_DEPTH_STENCIL, Swizzle::SW_64KB_Z_X),
        (45, ALLOW_DEPTH_STENCIL, Swizzle::SW_64KB_Z_X),
        // Isolate the actual depth/stencil layouts from optional Hi-Z.
        (40, ALLOW_DEPTH_STENCIL | 0x8000_0000, Swizzle::SW_64KB_Z_X),
        (45, ALLOW_DEPTH_STENCIL | 0x8000_0000, Swizzle::SW_64KB_Z_X),
    ] {
        for (samples, mips) in [(1, 1), (1, 9), (2, 1), (4, 1)] {
            cases.push(ResourceDesc {
                format,
                flags,
                samples,
                mips,
                depth_or_array: 2,
                layout: SWIZZLED | swizzle.0,
                ..base
            });
        }
    }
    // A mode can exist in the SDK enum without being a Scarlett texture
    // layout. Use ordinary sizes and other formats to check that boundary.
    for (dimension, format, width, height, depth_or_array) in [
        (3, 28, 64, 64, 1),
        (3, 10, 1920, 1080, 1),
        (3, 61, 128, 128, 6),
        (3, 98, 256, 256, 1),
        (TEXTURE_3D, 28, 32, 32, 8),
        (TEXTURE_3D, 10, 129, 65, 9),
    ] {
        cases.push(ResourceDesc {
            dimension,
            format,
            width,
            height,
            depth_or_array,
            mips: 1,
            layout: SWIZZLED | Swizzle::SW_4KB_R_X.0,
            ..base
        });
    }
    cases
}

fn difference<T: std::fmt::Debug + PartialEq>(
    differences: &mut Vec<String>,
    field: &str,
    ours: T,
    gdk: T,
) {
    if ours != gdk {
        differences.push(format!("{field}: ours {ours:?}, GDK {gdk:?}"));
    }
}

macro_rules! fields {
    ($diff:expr, $prefix:expr, $ours:expr, $gdk:expr; $($field:ident),+ $(,)?) => {
        $(difference($diff, &format!("{}{}", $prefix, stringify!($field)), $ours.$field, $gdk.$field);)+
    }
}

fn mip_count(plane: &PlaneOut) -> usize {
    (plane.standard_mips as usize + plane.tail_mips as usize).min(plane.mips.len())
}

fn report_extra_plane(differences: &mut Vec<String>, index: usize, side: &str, plane: &PlaneOut) {
    differences.push(format!(
        "plane[{index}] only in {side}: usage {}, size {}, offset {}, alignment {}, slice size {}, element bytes {}, standard mips {}, tail mips {}",
        plane.usage, plane.size, plane.offset, plane.alignment, plane.slice_size,
        plane.element_bytes, plane.standard_mips, plane.tail_mips,
    ));
    for (index, mip) in plane.mips[..mip_count(plane)].iter().enumerate() {
        differences.push(format!("  mip[{index}]: {mip:?}"));
    }
}

fn compare(desc: &ResourceDesc, create: Create) -> (Vec<String>, bool) {
    let (mut ours, mut gdk) = (LayoutOut::default(), LayoutOut::default());
    let (mut ours_ptr, mut gdk_ptr) = (null_mut(), null_mut());
    let ours_hr = XGCreateTextureComputer(desc, &mut ours_ptr);
    // SAFETY: the DLL has the SDK signature and gets a valid description and output.
    let gdk_hr = unsafe { create(desc, &mut gdk_ptr) };
    let mut differences = Vec::new();
    difference(
        &mut differences,
        "create HRESULT",
        ours_hr as u32,
        gdk_hr as u32,
    );
    let ours_obj = NonNull::new(ours_ptr).map(HleObject);
    let gdk_obj = NonNull::new(gdk_ptr.cast()).map(Object);
    let (Some(ours_obj), Some(gdk_obj)) = (ours_obj, gdk_obj) else {
        assert_eq!(ours_hr >= 0, !ours_ptr.is_null());
        assert_eq!(gdk_hr >= 0, !gdk_ptr.is_null());
        return (differences, false);
    };

    let ours_hr = layout(ours_ptr, &mut ours);
    // SAFETY: the computer is live and the output matches the SDK ABI.
    let gdk_hr = unsafe { (gdk_obj.vtable().layout)(gdk_obj.0.as_ptr(), &mut gdk) };
    difference(
        &mut differences,
        "layout HRESULT",
        ours_hr as u32,
        gdk_hr as u32,
    );
    if ours_hr < 0 || gdk_hr < 0 {
        return (differences, false);
    }
    fields!(&mut differences, "", ours, gdk; size, alignment, mips, planes, dimension);
    let computer = computer(ours_obj.0.as_ptr());
    let mut matched = [false; 4];
    let native_planes = &gdk.plane[..gdk.planes as usize];
    for (p, (ours, plane)) in ours.plane.iter().zip(&computer.texture.planes).enumerate() {
        // Hi-Z can precede the depth data in the GDK layout. Compare the
        // corresponding data planes and also report any change of index.
        let Some((native_index, gdk)) = native_planes
            .iter()
            .enumerate()
            .find(|(i, gdk)| !matched[*i] && ours.usage == gdk.usage)
        else {
            report_extra_plane(&mut differences, p, "ours", ours);
            continue;
        };
        matched[native_index] = true;
        let prefix = format!("plane[{p}].");
        difference(&mut differences, &format!("{prefix}index"), p, native_index);
        fields!(&mut differences, prefix, ours, gdk;
            size, slice_size, offset, alignment, element_bytes, standard_mips, tail_mips);
        let slice_strides = (ours.slice_size, gdk.slice_size);
        let shared_mips = mip_count(ours).min(mip_count(gdk));
        for (side, plane) in [("ours", ours), ("GDK", gdk)] {
            for (m, mip) in plane
                .mips
                .iter()
                .enumerate()
                .take(mip_count(plane))
                .skip(shared_mips)
            {
                differences.push(format!("{prefix}mip[{m}] only in {side}: {mip:?}"));
            }
        }
        for (m, (ours, gdk)) in ours
            .mips
            .iter()
            .zip(&gdk.mips)
            .take(shared_mips)
            .enumerate()
        {
            let prefix = format!("{prefix}mip[{m}].");
            fields!(&mut differences, prefix, ours, gdk;
                size, offset, slice_size, pitch_texels, pitch_bytes, alignment, padded, elements,
                texels, depth_or_array, samples, swizzle, bank_rotation, slice_depth, in_tail,
                tail_position);
            // SAFETY: the plane and mip are present on both implementations.
            let offset = unsafe {
                (gdk_obj.vtable().mip_offset)(gdk_obj.0.as_ptr(), native_index as u32, m as u32)
            };
            difference(
                &mut differences,
                &format!("{prefix}resource_offset"),
                plane.offset + ours.offset,
                offset,
            );
            for z in 0..ours.depth_or_array.min(gdk.depth_or_array) {
                // The mip's allocation within each slice or depth slab is
                // known even when the texel address needs pipe/bank XOR.
                let base = |offset, stride, depth: u32| offset + u64::from(z / depth) * stride;
                difference(
                    &mut differences,
                    &format!("{prefix}slice[{z}].mip_base"),
                    base(
                        plane.offset + ours.offset,
                        slice_strides.0,
                        ours.slice_depth,
                    ),
                    base(offset, slice_strides.1, gdk.slice_depth),
                );
                if plane.layout.addressable() {
                    // SAFETY: (0, 0, z) is inside this mip on both computers.
                    let offset = unsafe {
                        (gdk_obj.vtable().element_offset)(
                            gdk_obj.0.as_ptr(),
                            native_index as u32,
                            m as u32,
                            0,
                            0,
                            z,
                            0,
                            null_mut(),
                        )
                    };
                    let ours = plane.offset + plane.layout.offset(m as u32, 0, 0, z).unwrap();
                    difference(
                        &mut differences,
                        &format!("{prefix}slice[{z}].origin"),
                        ours,
                        offset,
                    );
                }
            }
        }
    }
    for (p, plane) in native_planes
        .iter()
        .enumerate()
        .filter(|(p, _)| !matched[*p])
    {
        report_extra_plane(&mut differences, p, "GDK", plane);
    }
    (differences, true)
}

#[test]
#[ignore = "needs VICTORY_XG_DLL pointing to the Scarlett GDK DLL"]
fn compare_gdk_layouts() {
    let path = std::env::var_os("VICTORY_XG_DLL").expect("set VICTORY_XG_DLL to xg_xs.dll");
    let library = native::library("xg_xs.dll").unwrap_or_else(|| panic!("cannot load {path:?}"));
    let name = c"XGCreateTextureComputer";
    // SAFETY: NUL-terminated export name.
    let proc = unsafe { library.proc(name.as_ptr().cast()) }.expect("XGCreateTextureComputer");
    let resolver = HleResolver::new(HostPolicy::none());
    for name in ["XGCreateTextureComputer", "XGSuggestSwizzleMode"] {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: name.into(),
        };
        let Resolution::Found {
            address,
            provenance: Provenance::Host,
        } = resolver.resolve("XG_XS.DLL", &symbol)
        else {
            panic!("{name} should resolve to the GDK");
        };
        assert_eq!(Some(address), library.resolve(&symbol));
    }
    let handle = LoadLibraryA(c"xg_xs.dll".as_ptr().cast());
    assert!(!handle.is_null());
    assert_eq!(
        GetProcAddress(handle, name.as_ptr().cast()) as usize,
        proc as usize
    );
    // Windows encodes an ordinal as a pointer with a zero high word.
    let ordinal = 13;
    let symbol = ImportSymbol::Ordinal(ordinal);
    if let Some(address) = library.resolve(&symbol) {
        assert_eq!(
            GetProcAddress(handle, ordinal as usize as _) as usize,
            address
        );
        assert!(matches!(
            resolver.resolve("xg_xs.dll", &symbol),
            Resolution::Found { address: found, provenance: Provenance::Host } if found == address
        ));
    }
    assert_eq!(FreeLibrary(handle), 1);
    // SAFETY: these exports are from the loaded SDK DLL, with its documented ABI.
    let create: Create = unsafe { std::mem::transmute(proc) };
    let cases = cases();
    let (mut layouts, mut differing) = (0, 0);
    for (index, desc) in cases.iter().enumerate() {
        let (differences, compared_layout) = compare(desc, create);
        layouts += usize::from(compared_layout);
        if !differences.is_empty() {
            differing += 1;
            println!("case {}: {desc:?}", index + 1);
            for diff in differences {
                println!("  {diff}");
            }
        }
    }
    println!(
        "{} cases, {layouts} layouts compared, {differing} cases differed",
        cases.len()
    );
    assert!(
        layouts > 0,
        "neither implementation produced a comparable layout"
    );
}
