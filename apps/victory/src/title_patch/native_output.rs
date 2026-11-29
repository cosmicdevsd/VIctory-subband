//! The DLSS profile selects the title's FidelityFX path. Its smaller
//! output keeps the Series X 4K SDR mode and UI canvas while allocating
//! the scene's output and the final UI targets at the size asked for. A
//! smaller host composition alone leaves the title's 4K targets in place.
//! The image patches are from DexNom/VIctory via
//! trustno1-coder/VIctory-NVIDIA (`native_1440p.rs`, GPL-3.0-or-later).

use anyhow::{Context, Result, ensure};
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_hle::streamline::Mode;
use victory_loader::PreparedImage;

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: &str = "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf";
const UI_CANVAS: [u32; 2] = [3840, 2160];
/// The immediate in the instruction that sizes the Series X UI pool.
const UI_POOL: u32 = 0x0247_ad4a;
/// The last video-settings store and its `vzeroupper`, in the common
/// settings copy. The title uses this copy at startup and on later updates.
const SETTINGS_COPY: u32 = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: &str =
    "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
const SETTINGS_COPY_LEN: usize = 11;
/// Padding between functions, inside the loaded code section.
const SETTINGS_CAVE: u32 = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;

/// The Series X selection normally returns renderer 6 (temporal). The
/// stock Series S check then selects the scaled branch of renderer 7.
const RENDERER: u32 = 0x007e_9421;
const STOCK_RENDERER: &str = "f0633abf37df17124108b1e37be64645bd4b2412b0524c2f89334f22bd948464";
const FFX_SIZING: u32 = 0x028e_f69a;
const STOCK_FFX_SIZING: &str = "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd";
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: &str = "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5";
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: &str = "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4";
const FFX_SCALE: u32 = 0x0615_d95c;
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    Stock,
    P1080,
    P1440,
}

impl Output {
    pub(crate) fn select(value: Option<&str>, default_1440p: bool) -> Result<Self> {
        let Some(text) = value else {
            return Ok(if default_1440p {
                Self::P1440
            } else {
                Self::Stock
            });
        };
        Ok(match text.trim().to_ascii_lowercase().as_str() {
            "stock" => Self::Stock,
            "1080p" => Self::P1080,
            "1440p" => Self::P1440,
            _ => anyhow::bail!("VICTORY_DLSS_OUTPUT={text}: expected 1080p, 1440p or stock"),
        })
    }

    pub(crate) fn size(self) -> Option<[u32; 2]> {
        match self {
            Self::Stock => None,
            Self::P1080 => Some([1920, 1080]),
            Self::P1440 => Some([2560, 1440]),
        }
    }
}

/// The original settings store, then the Series S legacy UI fields and
/// our output size. The copy's callers keep using the 4K UI layout, so the
/// HUD and pause map are laid out in the pixels they were authored for.
fn settings_cave(output: [u32; 2]) -> Vec<u8> {
    let mut code = Vec::with_capacity(SETTINGS_CAVE_LEN);
    code.extend_from_slice(&[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    code.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 1]); // mov byte [rsi+0x638], 1
    for (size, offset) in [(UI_CANVAS, 0x3c), (output, 0x54)] {
        code.extend_from_slice(&[0x48, 0xb8]); // mov rax, width and height
        code.extend_from_slice(&size[0].to_le_bytes());
        code.extend_from_slice(&size[1].to_le_bytes());
        code.extend_from_slice(&[0x48, 0x89, 0x86, offset, 0x06, 0, 0]); // mov [rsi+offset], rax
    }
    code.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = (SETTINGS_COPY + SETTINGS_COPY_LEN as u32) as i32
        - (SETTINGS_CAVE as i32 + code.len() as i32 + 5);
    code.push(0xe9);
    code.extend_from_slice(&back.to_le_bytes());
    code
}

/// The copy jumps to the replacement store and resumes just after this
/// span. The trailing NOPs fill the overwritten instructions.
fn settings_jump() -> [u8; SETTINGS_COPY_LEN] {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = SETTINGS_CAVE as i32 - (SETTINGS_COPY as i32 + 5);
    site[1..5].copy_from_slice(&to.to_le_bytes());
    site
}

/// A tiled RGBA8 UI surface occupies whole 64 KiB tiles. The UI allocator
/// checks the pool's unused space, so size it from both pairs of surfaces.
fn ui_pool_size(output: [u32; 2]) -> Result<u32> {
    let surface = |[width, height]: [u32; 2]| {
        Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth_or_array: 1,
            mips: 1,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D_X,
        })
        .map(|texture| texture.size.next_multiple_of(64 * 1024))
        .map_err(|error| anyhow::anyhow!("UI surface layout ({width}x{height}): {error:?}"))
    };
    Ok(u32::try_from(
        (2 * (surface(UI_CANVAS)? + surface(output)?)).next_multiple_of(2 << 20),
    )?)
}

pub(crate) fn supports(image: &PreparedImage) -> bool {
    image.original_hash.to_hex().as_str() == RETAIL_BUILD
}

/// Every site is checked against the retail image before any is written.
pub(crate) fn prepare(image: &mut PreparedImage, output: [u32; 2]) -> Result<()> {
    ensure!(
        supports(image),
        "VICTORY_DLSS_OUTPUT needs the Xbox Series retail build {RETAIL_BUILD}"
    );
    let sdr = field::<16>(image, SDR_MODE)?;
    ensure!(same(sdr, STOCK_SDR_MODE), "unexpected Series X SDR mode");
    let pool = field::<5>(image, UI_POOL)?;
    ensure!(
        *pool == [0xb9, 0, 0, 0, 4],
        "unexpected Series X UI pool size"
    );
    let site = field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)?;
    ensure!(same(site, STOCK_SETTINGS_COPY), "unexpected settings copy");
    let cave = field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)?;
    ensure!(
        cave.iter().all(|b| *b == 0xcc),
        "settings cave is not free padding"
    );
    let code = settings_cave(output);
    ensure!(
        code.len() <= SETTINGS_CAVE_LEN,
        "settings cave code too long"
    );
    let pool_size = ui_pool_size(output)?;

    field::<5>(image, UI_POOL)?[1..].copy_from_slice(&pool_size.to_le_bytes());
    field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)?[..code.len()].copy_from_slice(&code);
    *field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)? = settings_jump();
    Ok(())
}

/// Selects FidelityFX and pairs its scale with the temporal scene scale,
/// as the stock renderer does at 2/3. Streamline replaces its dispatches.
/// From the same forks' `native_1440p::prepare_upscaler`.
pub(crate) fn prepare_upscaler(image: &mut PreparedImage, mode: Mode) -> Result<()> {
    ensure!(
        supports(image),
        "the DLSS upscaler profile needs the Xbox Series retail build {RETAIL_BUILD}"
    );
    let stock_scale = (2.0f32 / 3.0).to_le_bytes();
    for (rva, matches, name) in [
        (
            RENDERER,
            same(field::<8>(image, RENDERER)?, STOCK_RENDERER),
            "renderer selection",
        ),
        (
            FFX_SIZING,
            same(field::<14>(image, FFX_SIZING)?, STOCK_FFX_SIZING),
            "FidelityFX size selection",
        ),
        (
            NATIVE_LOAD,
            same(field::<10>(image, NATIVE_LOAD)?, STOCK_NATIVE_LOAD),
            "FidelityFX native load",
        ),
        (
            SCALED_LOAD,
            same(field::<8>(image, SCALED_LOAD)?, STOCK_SCALED_LOAD),
            "FidelityFX scaled load",
        ),
        (
            FFX_SCALE,
            *field::<4>(image, FFX_SCALE)? == stock_scale,
            "FidelityFX scale",
        ),
        (
            TEMPORAL_SCALE,
            *field::<4>(image, TEMPORAL_SCALE)? == stock_scale,
            "temporal scale",
        ),
    ] {
        ensure!(matches, "unexpected {name} at title+{rva:#x}");
    }

    *field::<8>(image, RENDERER)? = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // mov eax, mode; mov [r14+0x90], eax; jmp scaled
    *field::<14>(image, FFX_SIZING)? = [
        0xb8,
        mode.ffx_mode(),
        0,
        0,
        0,
        0x41,
        0x89,
        0x86,
        0x90,
        0,
        0,
        0,
        0xeb,
        0x0a,
    ];
    let scale = mode.scale().to_le_bytes();
    if mode != Mode::Quality {
        // The unused branch has room for the new literal. Other code can
        // still use the stock 2/3 constant.
        let literal = NATIVE_LOAD + 4;
        *field::<4>(image, literal)? = scale;
        *field::<4>(image, SCALED_LOAD + 4)? =
            (literal as i32 - (SCALED_LOAD + 8) as i32).to_le_bytes();
    }
    *field::<4>(image, TEMPORAL_SCALE)? = scale;
    Ok(())
}

fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

fn field<const N: usize>(image: &mut PreparedImage, rva: u32) -> Result<&mut [u8; N]> {
    let offset = image
        .info
        .rva_to_file_offset(rva)
        .context("display profile field missing")? as usize;
    image
        .bytes
        .get_mut(offset..offset + N)
        .context("incomplete display profile field")?
        .try_into()
        .context("invalid display profile field length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_explicit_output_takes_precedence_over_the_profile_default() {
        assert_eq!(Output::select(None, true).unwrap(), Output::P1440);
        assert_eq!(Output::select(None, false).unwrap(), Output::Stock);
        assert_eq!(Output::select(Some("1080p"), true).unwrap(), Output::P1080);
        assert_eq!(Output::select(Some("stock"), true).unwrap(), Output::Stock);
        assert!(Output::select(Some("4K"), true).is_err());
    }

    #[test]
    fn native_output_preserves_the_ui_canvas_and_resizes_the_pool() {
        let jump = settings_jump();
        let to = i32::from_le_bytes(jump[1..5].try_into().unwrap());
        assert_eq!((SETTINGS_COPY + 5).wrapping_add_signed(to), SETTINGS_CAVE);
        for (output, pool_mib) in [(Output::P1080, 82), (Output::P1440, 94)] {
            let size = output.size().unwrap();
            let code = settings_cave(size);
            assert!(code.len() <= SETTINGS_CAVE_LEN);
            assert_eq!(
                code[17..25],
                [UI_CANVAS[0].to_le_bytes(), UI_CANVAS[1].to_le_bytes()].concat()
            );
            assert_eq!(
                code[34..42],
                [size[0].to_le_bytes(), size[1].to_le_bytes()].concat()
            );
            let back = i32::from_le_bytes(code[code.len() - 4..].try_into().unwrap());
            assert_eq!(
                (SETTINGS_CAVE + code.len() as u32).wrapping_add_signed(back),
                SETTINGS_COPY + SETTINGS_COPY_LEN as u32
            );
            assert_eq!(ui_pool_size(size).unwrap(), pool_mib << 20);
        }
    }
}
