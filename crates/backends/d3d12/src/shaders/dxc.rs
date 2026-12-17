// DXC, loaded when the first compiler is made from the `dxcompiler.dll` beside
// the module that holds this crate, or else from the DLL search path, which
// doesn't take that module's directory: hosts such as .NET and Python load the
// C library from a directory of their own. Where `dxil.dll` sits beside it,
// DXC validates and signs what it compiles.
//
// What it compiles is kept in the disk cache (`mln_gfx::disk_cache`), under
// the versions of the compiler and the validator, the arguments and the
// source, so that the next process loads it instead.

use std::ffi::{OsStr, OsString, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;

use mln_gfx::disk_cache::{self, DiskCache};
use mln_gfx::shaders::program::Stage;
use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, CLSID_DxcValidator, DXC_ARG_OPTIMIZATION_LEVEL3, DXC_CP_UTF8, DxcBuffer, IDxcBlob,
    IDxcCompiler3, IDxcResult, IDxcValidator, IDxcVersionInfo, IDxcVersionInfo2,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
    GetModuleHandleExW, GetProcAddress, LoadLibraryW,
};
use windows::core::{GUID, HRESULT, Interface, PCWSTR, s, w};

use crate::log_target;

#[derive(Clone, Copy)]
pub(super) enum EntryPoint<'a> {
    Program,
    /// Hosts supply their own entry point and use HLSL 2018.
    Host(&'a str),
}

/// `DxcCreateInstance`.
type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

/// A loaded library, freed when dropped.
struct Library(HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: nothing of the library's is in use: `Dxc` releases its
        // compiler first.
        let _ = unsafe { FreeLibrary(self.0) };
    }
}

/// Loads `dxcompiler.dll` from this module's directory, if it's there, or
/// else from the DLL search path.
fn load_library() -> Result<Library, String> {
    let beside = module_directory().map(|directory| directory.join("dxcompiler.dll")).filter(|path| path.is_file());
    let name = beside.as_deref().map_or(OsStr::new("dxcompiler.dll"), |path| path.as_os_str());
    let wide: Vec<u16> = name.encode_wide().chain([0]).collect();
    // SAFETY: the name is a valid string, and DXC's initialization is safe
    // to run.
    unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }.map(Library).map_err(|error| format!("{}: {error}", name.display()))
}

/// The directory of the executable or DLL that holds this crate.
fn module_directory() -> Option<PathBuf> {
    let mut module = HMODULE::default();
    // SAFETY: the address is this function's, in the module asked for, and
    // the handle is only read while the module is loaded, as it is while
    // this code runs.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            PCWSTR((module_directory as *const ()).cast::<u16>()),
            &raw mut module,
        )
    }
    .ok()?;
    // Room for the longest path that Windows has.
    let mut name = vec![0u16; 32_768];
    // SAFETY: the module is loaded, and the buffer is writable.
    let length = unsafe { GetModuleFileNameW(Some(module), &mut name) } as usize;
    name.truncate(length);
    PathBuf::from(OsString::from_wide(&name)).parent().map(PathBuf::from)
}

/// A DXC compiler.
pub(crate) struct Dxc {
    compiler: IDxcCompiler3,
    /// The versions of the compiler and the validator, which the DXIL
    /// depends on: the start of the disk cache's keys.
    versions: Vec<u8>,
    // After `compiler`, which is released first.
    _library: Library,
}

impl Dxc {
    /// The versions of the compiler and the validator, which the DXIL
    /// depends on.
    pub(super) fn versions(&self) -> &[u8] {
        &self.versions
    }

    /// Loads `dxcompiler.dll` and makes a compiler.
    pub(crate) fn load() -> Result<Dxc, String> {
        let library = load_library()?;
        // SAFETY: the library is loaded, and the name is a valid string.
        let create = unsafe { GetProcAddress(library.0, s!("DxcCreateInstance")) }
            .ok_or_else(|| "dxcompiler.dll has no DxcCreateInstance".to_owned())?;
        // SAFETY: `DxcCreateInstance` has this signature.
        let create: CreateInstance = unsafe { std::mem::transmute(create) };
        let mut compiler: Option<IDxcCompiler3> = None;
        // SAFETY: the pointer is to an interface of the IID asked for, which
        // `Option<IDxcCompiler3>` holds.
        unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, (&raw mut compiler).cast()) }
            .ok()
            .map_err(|error| format!("DxcCreateInstance: {error}"))?;
        let compiler = compiler.ok_or_else(|| "DxcCreateInstance made no compiler".to_owned())?;
        let mut validator: Option<IDxcValidator> = None;
        // SAFETY: as above, for the validator, which fails without
        // `dxil.dll`.
        let _ = unsafe { create(&CLSID_DxcValidator, &IDxcValidator::IID, (&raw mut validator).cast()) };
        let mut versions = b"dxc".to_vec();
        append_version(&mut versions, Some(&compiler));
        append_version(&mut versions, validator.as_ref());
        Ok(Dxc { compiler, versions, _library: library })
    }

    /// Compiles a stage's HLSL to DXIL, for shader model 6.0, or loads what
    /// a compile of the same left in `cache`.
    pub(super) fn compile(
        &self,
        stage: Stage,
        hlsl: &str,
        entry: EntryPoint<'_>,
        cache: Option<&DiskCache>,
    ) -> Result<Vec<u8>, String> {
        let Some(cache) = cache else { return self.compile_stage(stage, hlsl, entry) };
        let (name, key) = cache_entry(&self.versions, stage, hlsl, entry);
        if let Some(dxil) = cache.load(&name, &key) {
            return Ok(dxil);
        }
        let dxil = self.compile_stage(stage, hlsl, entry)?;
        cache.store(&name, &key, &dxil);
        Ok(dxil)
    }

    /// Compiles a stage's HLSL to DXIL without checking or updating the disk
    /// cache.
    pub(super) fn compile_stage(&self, stage: Stage, hlsl: &str, entry: EntryPoint<'_>) -> Result<Vec<u8>, String> {
        let (name, version) = entry_args(entry);
        let entry_point: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let arguments = stage_arguments(stage, PCWSTR(entry_point.as_ptr()), version);
        self.compile_uncached(hlsl, &arguments)
    }

    fn compile_uncached(&self, hlsl: &str, arguments: &[PCWSTR]) -> Result<Vec<u8>, String> {
        let source = DxcBuffer { Ptr: hlsl.as_ptr().cast(), Size: hlsl.len(), Encoding: DXC_CP_UTF8.0 };
        // SAFETY: the buffer and the arguments outlive the call.
        let result: IDxcResult = unsafe { self.compiler.Compile(&raw const source, Some(arguments), None) }
            .map_err(|error| format!("DXC: {error}"))?;
        // SAFETY: the result is DXC's, and the blobs it hands out live as
        // long as they are held.
        unsafe {
            let status = result.GetStatus().map_err(|error| format!("DXC: {error}"))?;
            if status.is_err() {
                let errors = result.GetErrorBuffer().map_err(|error| format!("DXC: {error}"))?;
                return Err(format!("DXC: {}", String::from_utf8_lossy(bytes(&errors))));
            }
            let object = result.GetResult().map_err(|error| format!("DXC: {error}"))?;
            Ok(bytes(&object).to_vec())
        }
    }
}

fn entry_args(entry: EntryPoint<'_>) -> (&str, PCWSTR) {
    match entry {
        EntryPoint::Program => ("main", w!("2021")),
        EntryPoint::Host(name) => (name, w!("2018")),
    }
}

fn stage_arguments(stage: Stage, entry_point: PCWSTR, version: PCWSTR) -> [PCWSTR; 9] {
    let profile = match stage {
        Stage::Vertex => w!("vs_6_0"),
        Stage::Fragment => w!("ps_6_0"),
    };
    [
        w!("-E"),
        entry_point,
        w!("-T"),
        profile,
        w!("-HV"),
        version,
        DXC_ARG_OPTIMIZATION_LEVEL3,
        w!("-no-warnings"),
        // Bindings come from ShaderKey, so the STAT reflection chunk is unused.
        w!("-Qstrip_reflect"),
    ]
}

/// Computes the disk-cache entry name and key for a stage without needing a
/// loaded DXC instance.
pub(super) fn cache_entry(dxc_versions: &[u8], stage: Stage, hlsl: &str, entry: EntryPoint<'_>) -> (String, Vec<u8>) {
    let (name, version) = entry_args(entry);
    let entry_point: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let arguments = stage_arguments(stage, PCWSTR(entry_point.as_ptr()), version);
    let mut key = dxc_versions.to_vec();
    for argument in arguments {
        // SAFETY: each argument is a string that ends with a null.
        for unit in unsafe { argument.as_wide() } {
            key.extend_from_slice(&unit.to_le_bytes());
        }
        key.extend_from_slice(&[0, 0]);
    }
    key.extend_from_slice(hlsl.as_bytes());
    let entry_name = disk_cache::entry_name("dxil", &key);
    (entry_name, key)
}

/// Appends the version of a DXC object, its commit where it reports one, or
/// a zero for none.
fn append_version(key: &mut Vec<u8>, object: Option<&impl Interface>) {
    let Some(info) = object.and_then(|object| object.cast::<IDxcVersionInfo>().ok()) else {
        key.push(0);
        return;
    };
    key.push(1);
    let (mut major, mut minor) = (0, 0);
    // SAFETY: the pointers are to live integers.
    if unsafe { info.GetVersion(&raw mut major, &raw mut minor) }.is_err() {
        tracing::debug!(target: log_target::RENDER, "DXC reports no version");
    }
    key.extend_from_slice(&major.to_le_bytes());
    key.extend_from_slice(&minor.to_le_bytes());
    let Ok(info) = info.cast::<IDxcVersionInfo2>() else { return };
    let (mut count, mut hash) = (0, std::ptr::null_mut());
    // SAFETY: the pointers are to a live integer and a live pointer, which
    // DXC sets to a string of its allocator's, freed here.
    unsafe {
        if info.GetCommitInfo(&raw mut count, &raw mut hash).is_ok() && !hash.is_null() {
            key.extend_from_slice(&count.to_le_bytes());
            key.extend_from_slice(std::ffi::CStr::from_ptr(hash).to_bytes());
            key.push(0);
        }
        if !hash.is_null() {
            CoTaskMemFree(Some(hash.cast_const().cast()));
        }
    }
}

/// The bytes of a blob.
///
/// # Safety
///
/// The blob's buffer is valid while it is held.
unsafe fn bytes(blob: &IDxcBlob) -> &[u8] {
    // SAFETY: the buffer is the blob's, `size` bytes long.
    unsafe {
        let (data, size) = (blob.GetBufferPointer(), blob.GetBufferSize());
        if size == 0 { &[] } else { std::slice::from_raw_parts(data.cast(), size) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_module_directory_is_the_one_that_holds_this_crate() {
        // A test executable links the crate statically.
        let executable = std::env::current_exe().unwrap();
        assert_eq!(module_directory().as_deref(), executable.parent());
    }
}
