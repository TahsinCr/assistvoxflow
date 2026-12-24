use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

const LIB_CANDIDATES: &[&str] = if cfg!(target_os = "windows") {
    &[
        "qvac-ggml-cuda.dll",
        "libqvac-ggml-cuda.dll",
        "ggml-cuda.dll",
        "libggml-cuda.dll",
    ]
} else {
    &["libqvac-ggml-cuda.so", "libggml-cuda.so"]
};

const ENV_LIB: &str = "ASSISTVOXFLOW_CUDA_LIB";
const ENV_LIB_DIR: &str = "ASSISTVOXFLOW_CUDA_LIB_DIR";
const ENV_CACHE_DIR: &str = "ASSISTVOXFLOW_CUDA_CACHE_DIR";
const NPM_PKG_BASE: &str = "assistvoxflow-cuda";

fn platform_tuple() -> Option<(&'static str, &'static str)> {
    match (env::consts::OS, env::consts::ARCH) {
        ("linux", "x86_64") => Some(("linux", "x64")),
        ("windows", "x86_64") => Some(("win32", "x64")),
        _ => None,
    }
}

/// Returns the immutable npm registry tarball URL for the current platform and crate version.
pub fn npm_tarball_url() -> Option<String> {
    let (os, arch) = platform_tuple()?;
    let pkg = format!("{NPM_PKG_BASE}-{os}-{arch}");
    Some(format!(
        "https://registry.npmjs.org/@tahsincr/{pkg}/-/{pkg}-{VERSION}.tgz"
    ))
}

/// Returns the cache directory used by [`ensure_backend`] to store the CUDA backend plugin.
pub fn cache_dir() -> PathBuf {
    if let Ok(custom) = env::var(ENV_CACHE_DIR) {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = env::var("LOCALAPPDATA") {
            return PathBuf::from(local)
                .join("assistvoxflow")
                .join("cuda")
                .join(VERSION);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg)
                    .join("assistvoxflow")
                    .join("cuda")
                    .join(VERSION);
            }
        }
        if let Ok(home) = env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".cache")
                    .join("assistvoxflow")
                    .join("cuda")
                    .join(VERSION);
            }
        }
    }
    env::temp_dir().join("assistvoxflow-cuda").join(VERSION)
}

fn find_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in LIB_CANDIDATES {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Locates an already-available CUDA GGML backend library (`libqvac-ggml-cuda.so` / `qvac-ggml-cuda.dll`).
///
/// Mirrors the lookup behavior of Python `assistvoxflow_cuda.backend_path()`.
pub fn backend_path() -> Option<PathBuf> {
    if let Ok(explicit) = env::var(ENV_LIB) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(dir) = env::var(ENV_LIB_DIR) {
        let p = PathBuf::from(dir);
        if let Some(found) = find_in_dir(&p)
            .or_else(|| find_in_dir(&p.join("lib")))
            .or_else(|| find_in_dir(&p.join("bin")))
        {
            return Some(found);
        }
    }
    let cached = cache_dir();
    if let Some(found) = find_in_dir(&cached)
        .or_else(|| find_in_dir(&cached.join("lib")))
        .or_else(|| find_in_dir(&cached.join("bin")))
    {
        return Some(found);
    }
    let local_dirs = [
        PathBuf::from("build-cuda/bin"),
        PathBuf::from("build-cuda/lib"),
        PathBuf::from("build-cuda/_deps/qvac_ggml-build/src"),
        PathBuf::from("build-package-cuda/bin"),
        PathBuf::from("build-package-cuda/lib"),
    ];
    for dir in &local_dirs {
        if let Some(found) = find_in_dir(dir) {
            return Some(found);
        }
    }
    None
}

/// Sets `GGML_BACKEND_PATH` to [`backend_path`] if it is not already configured.
///
/// Matches Python `assistvoxflow.configure_cuda_backend_env()` and Node.js auto-discovery.
pub fn configure_cuda_backend_env() -> Option<PathBuf> {
    if let Ok(existing) = env::var("GGML_BACKEND_PATH") {
        if !existing.trim().is_empty() {
            return Some(PathBuf::from(existing));
        }
    }
    let found = backend_path()?;
    env::set_var("GGML_BACKEND_PATH", &found);
    Some(found)
}

/// Returns the local CUDA backend plugin, downloading the version-matched prebuilt package
/// from the npm registry into [`cache_dir`] if it is not yet installed.
pub fn ensure_backend() -> Result<PathBuf, String> {
    if let Some(existing) = backend_path() {
        return Ok(existing);
    }
    let url = npm_tarball_url().ok_or_else(|| {
        format!(
            "No prebuilt assistvoxflow-cuda package is published for {}-{}",
            env::consts::OS,
            env::consts::ARCH
        )
    })?;
    let dest = cache_dir();
    fs::create_dir_all(&dest)
        .map_err(|e| format!("Failed to create cache directory {}: {e}", dest.display()))?;
    let archive = dest.join("cuda-backend.tgz.part");
    let curl_cmd = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let dl = Command::new(curl_cmd)
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(&archive)
        .arg(&url)
        .status()
        .map_err(|e| format!("Failed to execute {curl_cmd}: {e}"))?;
    if !dl.success() {
        let _ = fs::remove_file(&archive);
        return Err(format!("Failed to download CUDA backend from {url}"));
    }

    let member = if cfg!(target_os = "windows") {
        "package/bin"
    } else {
        "package/lib"
    };
    let extract = Command::new("tar")
        .arg("-xzf")
        .arg(&archive)
        .arg("-C")
        .arg(&dest)
        .arg("--strip-components=2")
        .arg(member)
        .status()
        .map_err(|e| format!("Failed to execute tar: {e}"))?;
    let _ = fs::remove_file(&archive);
    if !extract.success() {
        return Err(format!("Failed to extract {member} from CUDA backend archive"));
    }

    find_in_dir(&dest).ok_or_else(|| {
        format!(
            "CUDA backend library not found under {} after extraction",
            dest.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_url_match_version() {
        assert_eq!(VERSION, "1.5.0");
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(
                npm_tarball_url().as_deref(),
                Some("https://registry.npmjs.org/@tahsincr/assistvoxflow-cuda-linux-x64/-/assistvoxflow-cuda-linux-x64-1.5.0.tgz")
            );
        }
        assert!(cache_dir().to_string_lossy().contains(VERSION));
    }
}
