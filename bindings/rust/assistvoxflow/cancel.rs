use crate::sys;
use std::sync::Arc;

#[derive(Clone)]
pub struct CancelToken {
    inner: Arc<RawCancelToken>,
}

impl std::fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

struct RawCancelToken {
    ptr: *mut sys::avf_cancel_token_t,
}

unsafe impl Send for RawCancelToken {}
unsafe impl Sync for RawCancelToken {}

impl Drop for RawCancelToken {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::avf_cancel_token_free(self.ptr) };
        }
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        crate::check_abi().expect("cannot create cancel token");
        let ptr = unsafe { sys::avf_cancel_token_create() };
        assert!(!ptr.is_null(), "failed to allocate avf_cancel_token_t");
        Self { inner: Arc::new(RawCancelToken { ptr }) }
    }

    pub fn cancel(&self) {
        unsafe { sys::avf_cancel_token_cancel(self.inner.ptr) };
    }

    pub fn is_cancelled(&self) -> bool {
        unsafe { sys::avf_cancel_token_is_cancelled(self.inner.ptr) != 0 }
    }

    pub(crate) fn as_raw(&self) -> *mut sys::avf_cancel_token_t {
        self.inner.ptr
    }
}
