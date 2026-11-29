//! The developer's installed XG library, held for the life of the process
//! because the title keeps import pointers and texture computer vtables.

use std::ffi::CString;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::null_mut;
use std::sync::OnceLock;

use victory_pe::ImportSymbol;
use windows_sys::Win32::Foundation::FARPROC;
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

use crate::console::{self, Console};

/// The module handle as an integer so the process-wide cache can share it.
pub(crate) struct Library(usize);

impl Library {
    fn load(path: &Path) -> io::Result<Self> {
        let path = path.canonicalize()?;
        let path: Vec<_> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: this is the absolute path provided by the developer.
        let module = unsafe {
            LoadLibraryExW(
                path.as_ptr(),
                null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the library is loaded and this named export has the GDK's
        // signature. Set the console before exposing any functions to the title.
        unsafe {
            if let Some(set_hardware) =
                GetProcAddress(module, c"XGSetHardwareVersion".as_ptr().cast())
            {
                let set_hardware: unsafe extern "system" fn(u32) =
                    std::mem::transmute(set_hardware);
                const SCARLETT_LOCKHART: u32 = 4;
                const SCARLETT_ANACONDA: u32 = 5;
                set_hardware(match console::current() {
                    Console::SeriesX => SCARLETT_ANACONDA,
                    Console::SeriesS => SCARLETT_LOCKHART,
                });
            }
        }
        Ok(Self(module as usize))
    }

    /// Looks up a name or a Windows ordinal on the module we keep loaded.
    ///
    /// The caller must pass a NUL-terminated name or a 16-bit ordinal.
    pub(crate) unsafe fn proc(&self, name: *const u8) -> FARPROC {
        // SAFETY: the module stays loaded and the caller supplies the name or ordinal.
        unsafe { GetProcAddress(self.0 as _, name) }
    }

    pub(crate) fn resolve(&self, symbol: &ImportSymbol) -> Option<usize> {
        let function = match symbol {
            ImportSymbol::Name { name, .. } => {
                let name = CString::new(name.as_str()).ok()?;
                // SAFETY: CString supplies the terminator.
                unsafe { self.proc(name.as_ptr().cast()) }
            }
            // SAFETY: Windows encodes an ordinal in the low 16 bits.
            ImportSymbol::Ordinal(ordinal) => unsafe { self.proc(*ordinal as usize as _) },
        };
        function.map(|f| f as usize)
    }
}

pub(crate) fn library(dll: &str) -> Option<&'static Library> {
    if !dll.eq_ignore_ascii_case("xg_xs.dll") {
        return None;
    }
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let path = std::env::var_os("VICTORY_XG_DLL")?;
            match Library::load(Path::new(&path)) {
                Ok(library) => {
                    tracing::info!(?path, "using the local Scarlett XG library");
                    Some(library)
                }
                Err(error) => {
                    tracing::warn!(?path, %error, "cannot load VICTORY_XG_DLL; using XG HLE");
                    None
                }
            }
        })
        .as_ref()
}
