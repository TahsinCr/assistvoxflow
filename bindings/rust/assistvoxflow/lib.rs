pub mod cancel;
pub mod error;
pub mod hardware;
pub mod models;
pub mod session;
pub mod stt;
pub mod sys;

pub use cancel::CancelToken;
pub use error::{Error, Result};
pub use hardware::{
    abi_version, capabilities, hardware_profile, list_audio_devices, resource_usage, version,
    AudioDeviceInfo, BackendMode, Capabilities, DeviceType, HardwareProfile, ModelKind,
    ResourceUsage,
};
pub use models::{catalog_json, default_cache_dir, estimate_model_memory, verify_sha256, ModelManager, ModelSpec};
#[cfg(feature = "serde")]
pub use models::parse_catalog;
pub use session::{
    DeviceEvent, DeviceEventType, SessionTelemetry, SttStreamEvent, VadEvent, VadEventType,
    VoiceSession, VoiceSessionConfig,
};
pub use stt::{SttConfig, SttEngine, SttResult, SttSegment, SttStream, SttStreamConfig, SttStreamMode};

// Probe before any layout-dependent call, including by-value config defaults.
// Methods on successfully constructed handles inherit this check.
fn check_abi() -> Result<()> {
    let found = abi_version();
    if found != sys::AVF_ABI_VERSION {
        return Err(Error::LoadFailed(format!(
            "native AssistVoxFlow ABI {found:#08x}, expected {:#08x}", sys::AVF_ABI_VERSION
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn runtime_version_caps_catalog_and_memory() {
        assert_eq!(version(), "1.5.1");
        let caps = capabilities().expect("capabilities");
        assert_eq!(caps.abi_version, sys::AVF_ABI_VERSION);
        let hw = hardware_profile().expect("hardware_profile");
        assert!(hw.cpu_cores >= 1);
        let usage = resource_usage().expect("resource_usage");
        assert!(usage.vram_budget_is_advisory);
        let (vram, ram) = estimate_model_memory(ModelKind::Stt, "small", "q5_1").expect("estimate");
        assert!(vram > 0 && ram > 0);
        let raw = catalog_json().expect("catalog_json");
        assert!(raw.contains("\"schema_version\": 2"));
        #[cfg(feature = "serde")]
        {
            let specs = parse_catalog().expect("parse_catalog");
            assert!(specs.len() >= 40);
            let s3 = specs.iter().find(|s| s.name == "supertonic-3").expect("supertonic-3");
            assert_eq!(s3.language_count, 31);
        }
    }

    #[test]
    fn standalone_audio_pipeline_emits_processed_pcm() {
        let count = Arc::new(Mutex::new(0usize));
        let count_cb = Arc::clone(&count);
        let cfg = VoiceSessionConfig::standalone_audio().on_processed_pcm(move |pcm, _ts| {
            *count_cb.lock().unwrap() += pcm.len();
        });
        let session = VoiceSession::new(cfg).expect("session");
        session.start().expect("start");
        let pcm: Vec<f32> = (0..1600).map(|i| 0.05 * ((i as f32) * 0.1).sin()).collect();
        session.push_capture_pcm(&pcm).expect("push");
        session.flush().expect("flush");
        assert!(*count.lock().unwrap() >= pcm.len());
        let tel = session.telemetry().expect("telemetry");
        assert!(tel.processed_pcm_samples >= pcm.len() as u64);
        session.stop().expect("stop");
    }

    #[test]
    fn stt_engine_and_session_language_builders() {
        let cfg = VoiceSessionConfig::standalone_audio()
            .language("tr")
            .tts_language("en")
            .voice("F1");
        assert_eq!(cfg.stt_language.as_deref(), Some("tr"));
        assert_eq!(cfg.tts_language.as_deref(), Some("en"));
        assert_eq!(cfg.voice.as_deref(), Some("F1"));

        let stt_cfg = SttConfig::new("/nonexistent/model.gguf")
            .language("tr")
            .backend(BackendMode::Cpu)
            .max_threads(2)
            .max_vram_mb(512);
        let res = SttEngine::new(stt_cfg);
        assert!(matches!(res, Err(Error::NotFound(_))), "expected NotFound, got err");
    }
}
