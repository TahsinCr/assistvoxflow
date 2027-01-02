use crate::cancel::CancelToken;
use crate::error::{check_status, Error, Result};
use crate::hardware::ModelKind;
use crate::sys;
use std::ffi::{CStr, CString};
use std::os::raw::{c_int, c_void};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub kind: String,
    pub name: String,
    pub quant: String,
    pub filename: String,
    pub url: String,
    pub sha256: Option<String>,
    pub min_vram_mb: u32,
    pub min_ram_mb: u32,
    pub estimated_vram_mb: u32,
    pub estimated_ram_mb: u32,
    pub download_size_mb: Option<f64>,
    pub languages: Vec<String>,
    pub language_count: u32,
    pub auto_language_detection: bool,
    pub streaming: bool,
    pub file: bool,
}

pub fn catalog_json() -> Result<String> {
    crate::check_abi()?;
    let mut ptr = std::ptr::null_mut();
    let mut len: usize = 0;
    check_status(unsafe { sys::avf_catalog_get_json(&mut ptr, &mut len) })?;
    if ptr.is_null() {
        return Err(Error::Runtime("null catalog buffer".into()));
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
    let out = String::from_utf8_lossy(slice).into_owned();
    unsafe { sys::avf_string_free(ptr) };
    Ok(out)
}

pub fn default_cache_dir() -> Result<PathBuf> {
    crate::check_abi()?;
    let mut buf = vec![0u8; 1024];
    check_status(unsafe { sys::avf_model_default_cache_dir(buf.as_mut_ptr() as *mut _, buf.len()) })?;
    Ok(PathBuf::from(
        unsafe { CStr::from_ptr(buf.as_ptr() as *const _) }
            .to_string_lossy()
            .into_owned(),
    ))
}

pub fn estimate_model_memory(kind: ModelKind, name: &str, quant: &str) -> Result<(u32, u32)> {
    crate::check_abi()?;
    let c_name = CString::new(name).map_err(|_| Error::InvalidArg("NUL in name".into()))?;
    let c_quant = CString::new(quant).map_err(|_| Error::InvalidArg("NUL in quant".into()))?;
    let mut vram = 0u32;
    let mut ram = 0u32;
    check_status(unsafe {
        sys::avf_estimate_model_memory(kind.to_raw(), c_name.as_ptr(), c_quant.as_ptr(), &mut vram, &mut ram)
    })?;
    Ok((vram, ram))
}

pub fn verify_sha256(file_path: impl AsRef<Path>, expected_hex: &str) -> Result<()> {
    crate::check_abi()?;
    let c_path = CString::new(file_path.as_ref().to_string_lossy().as_ref())
        .map_err(|_| Error::InvalidArg("NUL in path".into()))?;
    let c_hex = CString::new(expected_hex).map_err(|_| Error::InvalidArg("NUL in sha256".into()))?;
    check_status(unsafe { sys::avf_model_verify_sha256(c_path.as_ptr(), c_hex.as_ptr()) })
}

#[derive(Debug, Clone, Default)]
pub struct ModelManager {
    cache_dir: Option<PathBuf>,
}

impl ModelManager {
    pub fn new(cache_dir: Option<PathBuf>) -> Self {
        Self { cache_dir }
    }

    pub fn cache_dir(&self) -> Result<PathBuf> {
        match &self.cache_dir {
            Some(p) => Ok(p.clone()),
            None => default_cache_dir(),
        }
    }

    pub fn resolve_cached(&self, kind: &str, name: &str, quant: &str) -> Result<PathBuf> {
        self.resolve_cached_with_verify(kind, name, quant, false)
    }

    pub fn resolve_cached_with_verify(
        &self,
        kind: &str,
        name: &str,
        quant: &str,
        verify: bool,
    ) -> Result<PathBuf> {
        crate::check_abi()?;
        let c_kind = CString::new(kind).map_err(|_| Error::InvalidArg("NUL in kind".into()))?;
        let c_name = CString::new(name).map_err(|_| Error::InvalidArg("NUL in name".into()))?;
        let c_quant = CString::new(quant).map_err(|_| Error::InvalidArg("NUL in quant".into()))?;
        let c_dir = match &self.cache_dir {
            Some(p) => Some(CString::new(p.to_string_lossy().as_ref()).map_err(|_| Error::InvalidArg("NUL in cache_dir".into()))?),
            None => None,
        };
        let mut buf = vec![0u8; 2048];
        check_status(unsafe {
            sys::avf_model_resolve_cached(
                c_kind.as_ptr(),
                c_name.as_ptr(),
                c_quant.as_ptr(),
                c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                if verify { 1 } else { 0 },
                buf.as_mut_ptr() as *mut _,
                buf.len(),
            )
        })?;
        Ok(PathBuf::from(
            unsafe { CStr::from_ptr(buf.as_ptr() as *const _) }
                .to_string_lossy()
                .into_owned(),
        ))
    }

    pub fn download<F>(
        &self,
        kind: &str,
        name: &str,
        quant: &str,
        cancel: Option<&CancelToken>,
        mut on_progress: Option<F>,
    ) -> Result<PathBuf>
    where
        F: FnMut(u64, u64) -> bool,
    {
        crate::check_abi()?;
        extern "C" fn trampoline<F: FnMut(u64, u64) -> bool>(dl: u64, total: u64, ud: *mut c_void) -> c_int {
            if ud.is_null() { return 0; }
            let cb = unsafe { &mut *(ud as *mut F) };
            // Returning nonzero requests cancellation. Never unwind through C.
            let keep = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(dl, total)));
            i32::from(!matches!(keep, Ok(true)))
        }
        let c_kind = CString::new(kind).map_err(|_| Error::InvalidArg("NUL in kind".into()))?;
        let c_name = CString::new(name).map_err(|_| Error::InvalidArg("NUL in name".into()))?;
        let c_quant = CString::new(quant).map_err(|_| Error::InvalidArg("NUL in quant".into()))?;
        let c_dir = match &self.cache_dir {
            Some(p) => Some(CString::new(p.to_string_lossy().as_ref()).map_err(|_| Error::InvalidArg("NUL in cache_dir".into()))?),
            None => None,
        };
        let (cb_fn, cb_data): (sys::avf_download_progress_cb_t, *mut c_void) = match on_progress.as_mut() {
            Some(f) => (Some(trampoline::<F>), f as *mut F as *mut c_void),
            None => (None, std::ptr::null_mut()),
        };
        let mut buf = vec![0u8; 2048];
        check_status(unsafe {
            sys::avf_model_download(
                c_kind.as_ptr(),
                c_name.as_ptr(),
                c_quant.as_ptr(),
                c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                cancel.map_or(std::ptr::null_mut(), CancelToken::as_raw),
                cb_fn,
                cb_data,
                buf.as_mut_ptr() as *mut _,
                buf.len(),
            )
        })?;
        Ok(PathBuf::from(
            unsafe { CStr::from_ptr(buf.as_ptr() as *const _) }
                .to_string_lossy()
                .into_owned(),
        ))
    }

    pub fn delete(&self, kind: &str, name: &str, quant: &str) -> Result<()> {
        crate::check_abi()?;
        let c_kind = CString::new(kind).map_err(|_| Error::InvalidArg("NUL in kind".into()))?;
        let c_name = CString::new(name).map_err(|_| Error::InvalidArg("NUL in name".into()))?;
        let c_quant = CString::new(quant).map_err(|_| Error::InvalidArg("NUL in quant".into()))?;
        let c_dir = match &self.cache_dir {
            Some(p) => Some(CString::new(p.to_string_lossy().as_ref()).map_err(|_| Error::InvalidArg("NUL in cache_dir".into()))?),
            None => None,
        };
        check_status(unsafe {
            sys::avf_model_delete(
                c_kind.as_ptr(),
                c_name.as_ptr(),
                c_quant.as_ptr(),
                c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            )
        })
    }

    #[cfg(feature = "async")]
    pub async fn download_async(&self, kind: String, name: String, quant: String, cancel: Option<CancelToken>) -> Result<PathBuf> {
        let mgr = self.clone();
        tokio::task::spawn_blocking(move || {
            mgr.download::<fn(u64, u64) -> bool>(&kind, &name, &quant, cancel.as_ref(), None)
        })
        .await
        .map_err(|e| Error::Runtime(format!("download task join error: {e}")))?
    }
}

#[cfg(feature = "serde")]
pub fn parse_catalog() -> Result<Vec<ModelSpec>> {
    let raw = catalog_json()?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| Error::Runtime(e.to_string()))?;
    let models = val
        .get("models")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::Runtime("catalog missing models array".into()))?;
    Ok(models
        .iter()
        .map(|m| {
            let caps = m.get("capabilities");
            ModelSpec {
                kind: m.get("kind").and_then(|v| v.as_str()).unwrap_or("").into(),
                name: m.get("name").and_then(|v| v.as_str()).unwrap_or("").into(),
                quant: m.get("quant").and_then(|v| v.as_str()).unwrap_or("").into(),
                filename: m.get("filename").and_then(|v| v.as_str()).unwrap_or("").into(),
                url: m.get("url").and_then(|v| v.as_str()).unwrap_or("").into(),
                sha256: m.get("sha256").and_then(|v| v.as_str()).map(String::from),
                min_vram_mb: m.get("min_vram_mb").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                min_ram_mb: m.get("min_ram_mb").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                estimated_vram_mb: m.get("estimated_vram_mb").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                estimated_ram_mb: m.get("estimated_ram_mb").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                download_size_mb: m.get("download_size_mb").and_then(|v| v.as_f64()),
                languages: m
                    .get("languages")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default(),
                language_count: m.get("language_count").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                auto_language_detection: m.get("auto_language_detection").and_then(|v| v.as_bool()).unwrap_or(false),
                streaming: caps.and_then(|c| c.get("streaming")).and_then(|v| v.as_bool()).unwrap_or(false),
                file: caps.and_then(|c| c.get("file")).and_then(|v| v.as_bool()).unwrap_or(false),
            }
        })
        .collect())
}
