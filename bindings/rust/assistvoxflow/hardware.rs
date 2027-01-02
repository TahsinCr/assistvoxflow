use crate::error::{check_status, Result};
use crate::sys;
use std::ffi::CStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    IGpu,
    Gpu,
    Npu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendMode {
    #[default]
    Auto,
    Cpu,
    Gpu,
    Vulkan,
    Metal,
    Cuda,
    OpenCl,
    Npu,
}

impl BackendMode {
    pub(crate) fn to_raw(self) -> sys::avf_backend_mode_t {
        match self {
            Self::Auto => sys::AVF_BACKEND_AUTO,
            Self::Cpu => sys::AVF_BACKEND_CPU,
            Self::Gpu => sys::AVF_BACKEND_GPU,
            Self::Vulkan => sys::AVF_BACKEND_VULKAN,
            Self::Metal => sys::AVF_BACKEND_METAL,
            Self::Cuda => sys::AVF_BACKEND_CUDA,
            Self::OpenCl => sys::AVF_BACKEND_OPENCL,
            Self::Npu => sys::AVF_BACKEND_NPU,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Stt,
    Tts,
    Vad,
    Denoiser,
}

impl ModelKind {
    pub(crate) fn to_raw(self) -> sys::avf_model_kind_t {
        match self {
            Self::Stt => sys::AVF_MODEL_STT,
            Self::Tts => sys::AVF_MODEL_TTS,
            Self::Vad => sys::AVF_MODEL_VAD,
            Self::Denoiser => sys::AVF_MODEL_DENOISER,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Capabilities {
    pub abi_version: u32,
    pub stt_enabled: bool,
    pub tts_enabled: bool,
    pub vad_enabled: bool,
    pub gtcrn_enabled: bool,
    pub aec3_enabled: bool,
    pub agc2_enabled: bool,
    pub audio_io_enabled: bool,
    pub vulkan_enabled: bool,
    pub cuda_enabled: bool,
    pub metal_enabled: bool,
    pub device_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct HardwareProfile {
    pub best_device: DeviceType,
    pub vram_mb: u32,
    pub ram_mb: u32,
    pub cpu_cores: u32,
    pub vulkan_available: bool,
    pub cuda_available: bool,
    pub metal_available: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ResourceUsage {
    pub rss_mb: u32,
    pub estimated_vram_mb: u32,
    pub vram_budget_mb: u32,
    pub active_threads: u32,
    pub vram_budget_is_advisory: bool,
}

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub index: i32,
    pub is_capture: bool,
    pub is_playback: bool,
    pub is_default: bool,
    pub is_loopback: bool,
    pub name: String,
}

pub fn version() -> &'static str {
    unsafe { CStr::from_ptr(sys::avf_version()).to_str().unwrap_or("") }
}

pub fn abi_version() -> u32 {
    unsafe { sys::avf_abi_version() }
}

pub fn capabilities() -> Result<Capabilities> {
    crate::check_abi()?;
    let mut raw = sys::avf_capabilities_t {
        struct_size: std::mem::size_of::<sys::avf_capabilities_t>() as u32,
        ..Default::default()
    };
    check_status(unsafe { sys::avf_get_capabilities(&mut raw) })?;
    Ok(Capabilities {
        abi_version: raw.abi_version,
        stt_enabled: raw.stt_enabled,
        tts_enabled: raw.tts_enabled,
        vad_enabled: raw.vad_enabled,
        gtcrn_enabled: raw.gtcrn_enabled,
        aec3_enabled: raw.aec3_enabled,
        agc2_enabled: raw.agc2_enabled,
        audio_io_enabled: raw.audio_io_enabled,
        vulkan_enabled: raw.vulkan_enabled,
        cuda_enabled: raw.cuda_enabled,
        metal_enabled: raw.metal_enabled,
        device_count: raw.device_count,
    })
}

pub fn hardware_profile() -> Result<HardwareProfile> {
    crate::check_abi()?;
    let mut raw = sys::avf_hardware_profile_t {
        struct_size: std::mem::size_of::<sys::avf_hardware_profile_t>() as u32,
        ..Default::default()
    };
    check_status(unsafe { sys::avf_get_hardware_profile(&mut raw) })?;
    let best_device = match raw.best_device {
        sys::AVF_DEVICE_IGPU => DeviceType::IGpu,
        sys::AVF_DEVICE_GPU => DeviceType::Gpu,
        sys::AVF_DEVICE_NPU => DeviceType::Npu,
        _ => DeviceType::Cpu,
    };
    Ok(HardwareProfile {
        best_device,
        vram_mb: raw.vram_mb,
        ram_mb: raw.ram_mb,
        cpu_cores: raw.cpu_cores,
        vulkan_available: raw.vulkan_available,
        cuda_available: raw.cuda_available,
        metal_available: raw.metal_available,
    })
}

pub fn resource_usage() -> Result<ResourceUsage> {
    crate::check_abi()?;
    let mut raw = sys::avf_resource_usage_t {
        struct_size: std::mem::size_of::<sys::avf_resource_usage_t>() as u32,
        ..Default::default()
    };
    check_status(unsafe { sys::avf_get_resource_usage(&mut raw) })?;
    Ok(ResourceUsage {
        rss_mb: raw.rss_mb,
        estimated_vram_mb: raw.estimated_vram_mb,
        vram_budget_mb: raw.vram_budget_mb,
        active_threads: raw.active_threads,
        vram_budget_is_advisory: raw.vram_budget_is_advisory,
    })
}

pub fn list_audio_devices(capture: bool) -> Result<Vec<AudioDeviceInfo>> {
    crate::check_abi()?;
    let mut count = 0usize;
    check_status(unsafe { sys::avf_audio_list_devices(capture, std::ptr::null_mut(), 0, &mut count) })?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut buf: Vec<sys::avf_audio_device_info_t> = (0..count)
        .map(|_| sys::avf_audio_device_info_t {
            index: 0,
            is_capture: false,
            is_playback: false,
            is_default: false,
            is_loopback: false,
            name: [0; 256],
        })
        .collect();
    check_status(unsafe { sys::avf_audio_list_devices(capture, buf.as_mut_ptr(), buf.len(), &mut count) })?;
    buf.truncate(count);
    Ok(buf
        .into_iter()
        .map(|d| AudioDeviceInfo {
            index: d.index,
            is_capture: d.is_capture,
            is_playback: d.is_playback,
            is_default: d.is_default,
            is_loopback: d.is_loopback,
            name: unsafe { CStr::from_ptr(d.name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
        })
        .collect())
}
