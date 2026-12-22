use crate::sys;
use std::ffi::CStr;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("load failed: {0}")]
    LoadFailed(String),
    #[error("unsupported backend: {0}")]
    UnsupportedBackend(String),
    #[error("no GPU available: {0}")]
    NoGpu(String),
    #[error("cancelled: {0}")]
    Cancelled(String),
    #[error("disabled feature: {0}")]
    DisabledFeature(String),
    #[error("out of memory: {0}")]
    OutOfMemory(String),
    #[error("network error: {0}")]
    Network(String),
    #[error("checksum mismatch: {0}")]
    ChecksumMismatch(String),
    #[error("audio device disconnected: {0}")]
    DeviceDisconnected(String),
    #[error("runtime error: {0}")]
    Runtime(String),
}

pub(crate) fn last_error_string() -> String {
    unsafe {
        let p = sys::avf_last_error();
        if p.is_null() {
            return "unknown error".into();
        }
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

pub(crate) fn check_status(rc: sys::avf_status_t) -> Result<()> {
    if rc == sys::AVF_OK {
        return Ok(());
    }
    let msg = last_error_string();
    Err(match rc {
        sys::AVF_ERR_INVALID_ARG => Error::InvalidArg(msg),
        sys::AVF_ERR_NOT_FOUND => Error::NotFound(msg),
        sys::AVF_ERR_LOAD_FAILED => Error::LoadFailed(msg),
        sys::AVF_ERR_UNSUPPORTED_BACKEND => Error::UnsupportedBackend(msg),
        sys::AVF_ERR_NO_GPU => Error::NoGpu(msg),
        sys::AVF_ERR_CANCELLED => Error::Cancelled(msg),
        sys::AVF_ERR_DISABLED_FEATURE => Error::DisabledFeature(msg),
        sys::AVF_ERR_OOM => Error::OutOfMemory(msg),
        sys::AVF_ERR_NETWORK => Error::Network(msg),
        sys::AVF_ERR_CHECKSUM => Error::ChecksumMismatch(msg),
        sys::AVF_ERR_DEVICE_DISCONNECTED => Error::DeviceDisconnected(msg),
        _ => Error::Runtime(msg),
    })
}
