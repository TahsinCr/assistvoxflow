use crate::error::{check_status, Error, Result};
use crate::hardware::BackendMode;
use crate::sys;
use std::ffi::{CStr, CString};
use std::os::raw::c_void;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEventType {
    Frame,
    SpeechStart,
    SpeechEnd,
}

#[derive(Debug, Clone, Copy)]
pub struct VadEvent {
    pub event_type: VadEventType,
    pub speech_prob: f32,
    pub is_speaking: bool,
    pub silence_duration_ms: i32,
    pub speech_duration_ms: i32,
    pub timestamp_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceEventType {
    Started,
    Stopped,
    Rerouted,
    Disconnected,
    Interrupted,
    Resumed,
}

#[derive(Debug, Clone, Copy)]
pub struct DeviceEvent {
    pub event_type: DeviceEventType,
    pub is_capture: bool,
    pub device_index: i32,
    pub timestamp_ms: i64,
}

#[derive(Debug, Clone)]
pub struct SttStreamEvent {
    pub confirmed_text: String,
    pub partial_text: String,
    pub is_final: bool,
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub inference_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SessionTelemetry {
    pub capture_input_frames_dropped: u64,
    pub capture_ring_frames_dropped: u64,
    pub playback_underrun_frames: u64,
    pub processed_pcm_samples: u64,
    pub utterances_completed: u64,
    pub last_vad_ms: f64,
    pub last_denoise_ms: f64,
    pub last_stt_ms: f64,
    pub last_end_to_end_ms: f64,
}

type ProcessedPcmCb = Box<dyn FnMut(&[f32], i64) + Send>;

// Capture, device and inference workers may enter different handlers concurrently.
// A panicking handler poisons only its own slot and is skipped on subsequent calls.
type Handler<T> = Option<Mutex<T>>;

fn invoke<T>(handler: &Handler<T>, call: impl FnOnce(&mut T)) {
    if let Some(slot) = handler {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Ok(mut callback) = slot.lock() {
                call(&mut callback);
            }
        }));
    }
}

#[derive(Default)]
struct Callbacks {
    on_processed_pcm: Handler<ProcessedPcmCb>,
    on_vad_event: Handler<Box<dyn FnMut(VadEvent) + Send>>,
    on_device_event: Handler<Box<dyn FnMut(DeviceEvent) + Send>>,
    on_stream_event: Handler<Box<dyn FnMut(SttStreamEvent) + Send>>,
}

#[derive(Default)]
pub struct VoiceSessionConfig {
    pub stt_model: Option<PathBuf>,
    pub tts_model: Option<PathBuf>,
    pub vad_model: Option<PathBuf>,
    pub denoiser_model: Option<PathBuf>,
    pub stt_language: Option<String>,
    pub tts_language: Option<String>,
    pub voice: Option<String>,
    pub enable_stt: bool,
    pub enable_tts: bool,
    pub enable_vad: bool,
    pub enable_denoiser: bool,
    pub enable_audio_proc: bool,
    pub enable_aec3: bool,
    pub enable_agc2: bool,
    pub enable_high_pass_filter: bool,
    pub enable_audio_io: bool,
    pub enable_barge_in: bool,
    pub streaming_stt: bool,
    pub backend: BackendMode,
    pub device_index: i32,
    pub max_vram_mb: u32,
    pub max_threads: u32,
    callbacks: Callbacks,
}

impl VoiceSessionConfig {
    pub fn standalone_audio() -> Self {
        Self {
            enable_stt: false,
            enable_tts: false,
            enable_vad: false,
            enable_denoiser: false,
            enable_audio_proc: true,
            enable_aec3: false,
            enable_agc2: true,
            enable_high_pass_filter: true,
            enable_audio_io: false,
            enable_barge_in: false,
            streaming_stt: false,
            backend: BackendMode::Auto,
            device_index: -1,
            max_vram_mb: 0,
            max_threads: 0,
            ..Default::default()
        }
    }

    pub fn vad_model(mut self, path: impl Into<PathBuf>) -> Self {
        self.vad_model = Some(path.into());
        self.enable_vad = true;
        self
    }

    pub fn stt_model(mut self, path: impl Into<PathBuf>) -> Self {
        self.stt_model = Some(path.into());
        self.enable_stt = true;
        self
    }

    pub fn language(mut self, lang: impl Into<String>) -> Self {
        self.stt_language = Some(lang.into());
        self
    }

    pub fn tts_language(mut self, lang: impl Into<String>) -> Self {
        self.tts_language = Some(lang.into());
        self
    }

    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    pub fn on_processed_pcm<F>(mut self, f: F) -> Self
    where
        F: FnMut(&[f32], i64) + Send + 'static,
    {
        self.callbacks.on_processed_pcm = Some(Mutex::new(Box::new(f)));
        self
    }

    pub fn on_vad_event<F>(mut self, f: F) -> Self
    where
        F: FnMut(VadEvent) + Send + 'static,
    {
        self.callbacks.on_vad_event = Some(Mutex::new(Box::new(f)));
        self
    }

    pub fn on_device_event<F>(mut self, f: F) -> Self
    where
        F: FnMut(DeviceEvent) + Send + 'static,
    {
        self.callbacks.on_device_event = Some(Mutex::new(Box::new(f)));
        self
    }

    pub fn on_stream_event<F>(mut self, f: F) -> Self
    where
        F: FnMut(SttStreamEvent) + Send + 'static,
    {
        self.callbacks.on_stream_event = Some(Mutex::new(Box::new(f)));
        self
    }
}

extern "C" fn pcm_trampoline(pcm: *const f32, n: usize, ts_ms: i64, ud: *mut c_void) {
    if ud.is_null() || pcm.is_null() { return; }
    let cbs = unsafe { &*(ud as *const Callbacks) };
    invoke(&cbs.on_processed_pcm, |f| {
        let slice = unsafe { std::slice::from_raw_parts(pcm, n) };
        f(slice, ts_ms);
    });
}

extern "C" fn vad_trampoline(ev: *const sys::avf_vad_event_t, ud: *mut c_void) {
    if ud.is_null() || ev.is_null() { return; }
    let cbs = unsafe { &*(ud as *const Callbacks) };
    invoke(&cbs.on_vad_event, |f| {
        let e = unsafe { &*ev };
        let event_type = match e.event_type {
            sys::AVF_VAD_EVENT_SPEECH_START => VadEventType::SpeechStart,
            sys::AVF_VAD_EVENT_SPEECH_END => VadEventType::SpeechEnd,
            _ => VadEventType::Frame,
        };
        f(VadEvent {
            event_type,
            speech_prob: e.speech_prob,
            is_speaking: e.is_speaking,
            silence_duration_ms: e.silence_duration_ms,
            speech_duration_ms: e.speech_duration_ms,
            timestamp_ms: e.timestamp_ms,
        });
    });
}

extern "C" fn dev_trampoline(ev: *const sys::avf_device_event_t, ud: *mut c_void) {
    if ud.is_null() || ev.is_null() { return; }
    let cbs = unsafe { &*(ud as *const Callbacks) };
    invoke(&cbs.on_device_event, |f| {
        let e = unsafe { &*ev };
        let event_type = match e.event_type {
            sys::AVF_DEVICE_EVENT_STARTED => DeviceEventType::Started,
            sys::AVF_DEVICE_EVENT_REROUTED => DeviceEventType::Rerouted,
            sys::AVF_DEVICE_EVENT_DISCONNECTED => DeviceEventType::Disconnected,
            sys::AVF_DEVICE_EVENT_INTERRUPTED => DeviceEventType::Interrupted,
            sys::AVF_DEVICE_EVENT_RESUMED => DeviceEventType::Resumed,
            _ => DeviceEventType::Stopped,
        };
        f(DeviceEvent {
            event_type,
            is_capture: e.is_capture,
            device_index: e.device_index,
            timestamp_ms: e.timestamp_ms,
        });
    });
}

extern "C" fn stream_trampoline(ev: *const sys::avf_stt_stream_event_t, ud: *mut c_void) {
    if ud.is_null() || ev.is_null() { return; }
    let cbs = unsafe { &*(ud as *const Callbacks) };
    invoke(&cbs.on_stream_event, |f| {
        let e = unsafe { &*ev };
        let confirmed_text = if e.confirmed_text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(e.confirmed_text) }.to_string_lossy().into_owned()
        };
        let partial_text = if e.partial_text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(e.partial_text) }.to_string_lossy().into_owned()
        };
        f(SttStreamEvent {
            confirmed_text,
            partial_text,
            is_final: e.is_final,
            t0_ms: e.t0_ms,
            t1_ms: e.t1_ms,
            inference_ms: e.inference_ms,
        });
    });
}

pub struct VoiceSession {
    ptr: *mut sys::avf_session_t,
    callbacks: Option<Box<Callbacks>>,
}

unsafe impl Send for VoiceSession {}

impl Drop for VoiceSession {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sys::avf_session_destroy(&mut self.ptr);
            }
            if !self.ptr.is_null() {
                // Native workers may still dereference user_data after a failed join.
                std::mem::forget(self.callbacks.take());
            }
        }
    }
}

impl VoiceSession {
    pub fn new(config: VoiceSessionConfig) -> Result<Self> {
        crate::check_abi()?;
        let to_c = |p: &Option<PathBuf>| -> Result<Option<CString>> {
            match p {
                Some(path) => Ok(Some(
                    CString::new(path.to_string_lossy().as_ref())
                        .map_err(|_| Error::InvalidArg("NUL in path".into()))?,
                )),
                None => Ok(None),
            }
        };
        let to_c_str = |s: &Option<String>| -> Result<Option<CString>> {
            match s {
                Some(v) => Ok(Some(
                    CString::new(v.as_str())
                        .map_err(|_| Error::InvalidArg("NUL in string option".into()))?,
                )),
                None => Ok(None),
            }
        };
        let c_stt = to_c(&config.stt_model)?;
        let c_tts = to_c(&config.tts_model)?;
        let c_vad = to_c(&config.vad_model)?;
        let c_dn = to_c(&config.denoiser_model)?;
        let c_stt_lang = to_c_str(&config.stt_language)?;
        let c_tts_lang = to_c_str(&config.tts_language)?;
        let c_voice = to_c_str(&config.voice)?;
        let mut cbs = Box::new(config.callbacks);

        let mut raw = unsafe { sys::avf_session_config_default() };
        raw.stt.model_path = c_stt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if let Some(lang) = c_stt_lang.as_ref() {
            raw.stt.language = lang.as_ptr();
        }
        raw.stt.backend = config.backend.to_raw();
        raw.stt.device_index = config.device_index;
        raw.stt.max_vram_mb = config.max_vram_mb;
        raw.stt.max_threads = config.max_threads;
        raw.tts.model_path = c_tts.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if let Some(lang) = c_tts_lang.as_ref() {
            raw.tts.language = lang.as_ptr();
        }
        if let Some(voice) = c_voice.as_ref() {
            raw.tts.voice = voice.as_ptr();
        }
        raw.tts.backend = config.backend.to_raw();
        raw.tts.device_index = config.device_index;
        raw.tts.max_vram_mb = config.max_vram_mb;
        raw.tts.max_threads = config.max_threads;
        raw.vad.model_path = c_vad.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        raw.denoiser.model_path = c_dn.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        raw.audio_proc.enable_aec3 = config.enable_aec3;
        raw.audio_proc.enable_agc2 = config.enable_agc2;
        raw.audio_proc.enable_high_pass_filter = config.enable_high_pass_filter;
        raw.enable_stt = config.enable_stt;
        raw.enable_tts = config.enable_tts;
        raw.enable_vad = config.enable_vad;
        raw.enable_denoiser = config.enable_denoiser;
        raw.enable_audio_proc = config.enable_audio_proc;
        raw.enable_audio_io = config.enable_audio_io;
        raw.enable_barge_in = config.enable_barge_in;
        raw.stt_stream_mode = if config.streaming_stt {
            sys::AVF_STT_STREAM_AUTO
        } else {
            sys::AVF_STT_STREAM_NONE
        };
        raw.user_data = cbs.as_mut() as *mut Callbacks as *mut c_void;
        raw.on_processed_pcm = if cbs.on_processed_pcm.is_some() { Some(pcm_trampoline) } else { None };
        raw.on_vad_event = if cbs.on_vad_event.is_some() { Some(vad_trampoline) } else { None };
        raw.on_device_event = if cbs.on_device_event.is_some() { Some(dev_trampoline) } else { None };
        raw.on_stream_event = if cbs.on_stream_event.is_some() { Some(stream_trampoline) } else { None };

        let mut ptr = std::ptr::null_mut();
        check_status(unsafe { sys::avf_session_create(&raw, &mut ptr) })?;
        Ok(Self { ptr, callbacks: Some(cbs) })
    }

    pub fn start(&self) -> Result<()> {
        check_status(unsafe { sys::avf_session_start(self.ptr) })
    }

    pub fn stop(&self) -> Result<()> {
        check_status(unsafe { sys::avf_session_stop(self.ptr) })
    }

    pub fn is_running(&self) -> bool {
        unsafe { sys::avf_session_is_running(self.ptr) }
    }

    pub fn push_capture_pcm(&self, samples_16k_f32: &[f32]) -> Result<()> {
        check_status(unsafe {
            sys::avf_session_push_capture_pcm(self.ptr, samples_16k_f32.as_ptr(), samples_16k_f32.len())
        })
    }

    pub fn flush(&self) -> Result<()> {
        check_status(unsafe { sys::avf_session_flush(self.ptr) })
    }

    pub fn reset(&self) -> Result<()> {
        check_status(unsafe { sys::avf_session_reset(self.ptr) })
    }

    pub fn interrupt(&self) {
        unsafe { sys::avf_session_interrupt(self.ptr) };
    }

    pub fn telemetry(&self) -> Result<SessionTelemetry> {
        let mut raw = sys::avf_session_telemetry_t {
            struct_size: std::mem::size_of::<sys::avf_session_telemetry_t>() as u32,
            ..Default::default()
        };
        if !unsafe { sys::avf_session_get_telemetry(self.ptr, &mut raw) } {
            return Err(Error::Runtime("failed to read session telemetry".into()));
        }
        Ok(SessionTelemetry {
            capture_input_frames_dropped: raw.capture_input_frames_dropped,
            capture_ring_frames_dropped: raw.capture_ring_frames_dropped,
            playback_underrun_frames: raw.playback_underrun_frames,
            processed_pcm_samples: raw.processed_pcm_samples,
            utterances_completed: raw.utterances_completed,
            last_vad_ms: raw.last_vad_ms,
            last_denoise_ms: raw.last_denoise_ms,
            last_stt_ms: raw.last_stt_ms,
            last_end_to_end_ms: raw.last_end_to_end_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_panic_disables_only_that_handler() {
        let mut callbacks = Callbacks {
            on_processed_pcm: Some(Mutex::new(Box::new(|_, _| panic!("callback")))),
            ..Callbacks::default()
        };
        let data = std::ptr::addr_of_mut!(callbacks).cast();
        pcm_trampoline(&0.0, 1, 0, data);
        assert!(callbacks.on_processed_pcm.as_ref().unwrap().is_poisoned());
        pcm_trampoline(&0.0, 1, 0, data);
    }
}
