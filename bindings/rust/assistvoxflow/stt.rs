use crate::error::{check_status, Error, Result};
use crate::hardware::BackendMode;
use crate::session::SttStreamEvent;
use crate::sys;
use std::ffi::{CStr, CString};
use std::os::raw::c_void;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SttSegment {
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct SttResult {
    pub text: String,
    pub language: String,
    pub segments: Vec<SttSegment>,
}

struct OwnedRawResult(sys::avf_stt_result_t);

impl Drop for OwnedRawResult {
    fn drop(&mut self) {
        unsafe { sys::avf_stt_result_free(&mut self.0) };
    }
}

impl OwnedRawResult {
    fn into_safe(self) -> SttResult {
        let text = if self.0.text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(self.0.text) }
                .to_string_lossy()
                .into_owned()
        };
        let language = unsafe { CStr::from_ptr(self.0.language.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut segments = Vec::with_capacity(self.0.n_segments);
        if !self.0.segments.is_null() && self.0.n_segments > 0 {
            let raw_segs = unsafe { std::slice::from_raw_parts(self.0.segments, self.0.n_segments) };
            for s in raw_segs {
                let seg_text = if s.text.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(s.text) }
                        .to_string_lossy()
                        .into_owned()
                };
                segments.push(SttSegment {
                    t0_ms: s.t0_ms,
                    t1_ms: s.t1_ms,
                    text: seg_text,
                });
            }
        }
        SttResult {
            text,
            language,
            segments,
        }
    }
}

fn empty_raw_result() -> sys::avf_stt_result_t {
    sys::avf_stt_result_t {
        text: std::ptr::null_mut(),
        language: [0; 16],
        segments: std::ptr::null_mut(),
        n_segments: 0,
    }
}

#[derive(Debug, Clone)]
pub struct SttConfig {
    pub model_path: PathBuf,
    pub language: Option<String>,
    pub backend: BackendMode,
    pub device_index: i32,
    pub threads: i32,
    pub temperature: f32,
    pub max_vram_mb: u32,
    pub max_threads: u32,
}

impl SttConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            language: None,
            backend: BackendMode::Auto,
            device_index: -1,
            threads: 0,
            temperature: 0.0,
            max_vram_mb: 0,
            max_threads: 0,
        }
    }

    pub fn language(mut self, lang: impl Into<String>) -> Self {
        self.language = Some(lang.into());
        self
    }

    pub fn backend(mut self, backend: BackendMode) -> Self {
        self.backend = backend;
        self
    }

    pub fn device_index(mut self, index: i32) -> Self {
        self.device_index = index;
        self
    }

    pub fn threads(mut self, threads: i32) -> Self {
        self.threads = threads;
        self
    }

    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn max_vram_mb(mut self, mb: u32) -> Self {
        self.max_vram_mb = mb;
        self
    }

    pub fn max_threads(mut self, threads: u32) -> Self {
        self.max_threads = threads;
        self
    }
}

pub struct SttEngine {
    ptr: *mut sys::avf_stt_t,
}

unsafe impl Send for SttEngine {}

impl Drop for SttEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::avf_stt_free(self.ptr) };
        }
    }
}

impl SttEngine {
    pub fn new(config: SttConfig) -> Result<Self> {
        crate::check_abi()?;
        let c_path = CString::new(config.model_path.to_string_lossy().as_ref())
            .map_err(|_| Error::InvalidArg("NUL in model_path".into()))?;
        let c_lang = match &config.language {
            Some(l) => Some(
                CString::new(l.as_str())
                    .map_err(|_| Error::InvalidArg("NUL in language".into()))?,
            ),
            None => None,
        };
        let mut raw = unsafe { sys::avf_stt_config_default() };
        raw.model_path = c_path.as_ptr();
        if let Some(l) = &c_lang {
            raw.language = l.as_ptr();
        }
        raw.backend = config.backend.to_raw();
        raw.device_index = config.device_index;
        raw.threads = config.threads;
        raw.temperature = config.temperature;
        raw.max_vram_mb = config.max_vram_mb;
        raw.max_threads = config.max_threads;

        let mut ptr = std::ptr::null_mut();
        check_status(unsafe { sys::avf_stt_create(&raw, &mut ptr) })?;
        Ok(Self { ptr })
    }

    pub fn active_backend(&self) -> String {
        let p = unsafe { sys::avf_stt_active_backend(self.ptr) };
        if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    pub fn transcribe_pcm(&mut self, samples_16k_f32: &[f32]) -> Result<SttResult> {
        let mut raw = OwnedRawResult(empty_raw_result());
        check_status(unsafe {
            sys::avf_stt_transcribe_pcm(
                self.ptr,
                samples_16k_f32.as_ptr(),
                samples_16k_f32.len(),
                &mut raw.0,
            )
        })?;
        Ok(raw.into_safe())
    }

    pub fn transcribe_file(&mut self, path: impl AsRef<Path>) -> Result<SttResult> {
        let c_path = CString::new(path.as_ref().to_string_lossy().as_ref())
            .map_err(|_| Error::InvalidArg("NUL in audio path".into()))?;
        let mut raw = OwnedRawResult(empty_raw_result());
        check_status(unsafe {
            sys::avf_stt_transcribe_file(
                self.ptr,
                c_path.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut raw.0,
            )
        })?;
        Ok(raw.into_safe())
    }

    pub fn stream(&mut self, config: SttStreamConfig) -> Result<SttStream<'_>> {
        SttStream::new(self, config)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SttStreamMode {
    #[default]
    Auto,
    LocalAgreement,
    TokenTimestamps,
}

impl SttStreamMode {
    fn to_raw(self) -> sys::avf_stt_stream_mode_t {
        match self {
            Self::Auto => sys::AVF_STT_STREAM_AUTO,
            Self::LocalAgreement => sys::AVF_STT_STREAM_LOCAL_AGREEMENT,
            Self::TokenTimestamps => sys::AVF_STT_STREAM_TOKEN_TIMESTAMPS,
        }
    }
}

type StreamEventCb = Box<dyn FnMut(SttStreamEvent) + Send>;

#[derive(Default)]
pub struct SttStreamConfig {
    pub mode: SttStreamMode,
    pub step_ms: i32,
    pub max_window_ms: i32,
    pub timestamp_tail_frames: i32,
    pub adaptive_final_refinement: bool,
    on_stream_event: Option<StreamEventCb>,
}

impl SttStreamConfig {
    pub fn mode(mut self, mode: SttStreamMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn on_stream_event<F>(mut self, f: F) -> Self
    where
        F: FnMut(SttStreamEvent) + Send + 'static,
    {
        self.on_stream_event = Some(Box::new(f));
        self
    }
}

extern "C" fn stt_stream_event_trampoline(ev: *const sys::avf_stt_stream_event_t, ud: *mut c_void) {
    if ud.is_null() || ev.is_null() {
        return;
    }
    let slot = unsafe { &mut *(ud as *mut Option<StreamEventCb>) };
    if let Some(f) = slot.as_mut() {
        let e = unsafe { &*ev };
        let confirmed_text = if e.confirmed_text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(e.confirmed_text) }
                .to_string_lossy()
                .into_owned()
        };
        let partial_text = if e.partial_text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(e.partial_text) }
                .to_string_lossy()
                .into_owned()
        };
        let event = SttStreamEvent {
            confirmed_text,
            partial_text,
            is_final: e.is_final,
            t0_ms: e.t0_ms,
            t1_ms: e.t1_ms,
            inference_ms: e.inference_ms,
        };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(event))).is_err() {
            *slot = None;
        }
    }
}

pub struct SttStream<'a> {
    ptr: *mut sys::avf_stt_stream_t,
    _engine: &'a mut SttEngine,
    _cb: Box<Option<StreamEventCb>>,
}

unsafe impl Send for SttStream<'_> {}

impl Drop for SttStream<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sys::avf_stt_stream_free(self.ptr) };
        }
    }
}

impl<'a> SttStream<'a> {
    fn new(engine: &'a mut SttEngine, config: SttStreamConfig) -> Result<Self> {
        let mut cb = Box::new(config.on_stream_event);
        let mut raw = unsafe { sys::avf_stt_stream_config_default() };
        raw.mode = config.mode.to_raw();
        if config.step_ms > 0 {
            raw.step_ms = config.step_ms;
        }
        if config.max_window_ms > 0 {
            raw.max_window_ms = config.max_window_ms;
        }
        if config.timestamp_tail_frames > 0 {
            raw.timestamp_tail_frames = config.timestamp_tail_frames;
        }
        if config.adaptive_final_refinement {
            raw.adaptive_final_refinement = true;
        }
        if cb.is_some() {
            raw.on_stream_event = Some(stt_stream_event_trampoline);
            raw.user_data = cb.as_mut() as *mut Option<StreamEventCb> as *mut c_void;
        }

        let mut ptr = std::ptr::null_mut();
        check_status(unsafe { sys::avf_stt_stream_create(engine.ptr, &raw, &mut ptr) })?;
        Ok(Self {
            ptr,
            _engine: engine,
            _cb: cb,
        })
    }

    pub fn push_pcm(&mut self, samples_16k_f32: &[f32]) -> Result<()> {
        check_status(unsafe {
            sys::avf_stt_stream_push_pcm(
                self.ptr,
                samples_16k_f32.as_ptr(),
                samples_16k_f32.len(),
            )
        })
    }

    pub fn flush(&mut self) -> Result<SttResult> {
        let mut raw = OwnedRawResult(empty_raw_result());
        check_status(unsafe { sys::avf_stt_stream_flush(self.ptr, &mut raw.0) })?;
        Ok(raw.into_safe())
    }

    pub fn reset(&mut self) {
        unsafe { sys::avf_stt_stream_reset(self.ptr) };
    }
}
