use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn static_lib_name(target_os: &str) -> &'static str {
    if target_os == "windows" {
        "assistvoxflow.lib"
    } else {
        "libassistvoxflow.a"
    }
}

fn shared_lib_names(target_os: &str) -> &'static [&'static str] {
    match target_os {
        "windows" => &["assistvoxflow-2.dll", "assistvoxflow.lib"],
        "macos" | "ios" => &["libassistvoxflow.dylib"],
        _ => &["libassistvoxflow.so"],
    }
}

fn find_prebuilt_lib(dir: &Path, target_os: &str) -> Option<(PathBuf, bool)> {
    let static_name = static_lib_name(target_os);
    if shared_lib_names(target_os)
        .iter()
        .any(|name| *name != static_name && dir.join(name).exists())
    {
        return Some((dir.to_path_buf(), true));
    }
    if dir.join(static_name).exists() {
        return Some((dir.to_path_buf(), false));
    }
    None
}

fn link_optional_static(lib_name: &str, search_dirs: &[PathBuf], target_os: &str) {
    let file_name = if target_os == "windows" {
        format!("{lib_name}.lib")
    } else {
        format!("lib{lib_name}.a")
    };
    for dir in search_dirs {
        if dir.join(&file_name).is_file() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static={lib_name}");
            return;
        }
    }
}

fn cmake_cache_has_openmp(build_dir: &Path) -> bool {
    let cache = build_dir.join("CMakeCache.txt");
    let Ok(text) = fs::read_to_string(cache) else {
        return false;
    };
    text.lines().any(|line| {
        line.starts_with("OpenMP_CXX_LIB_NAMES:")
            && !line.ends_with('=')
            && !line.ends_with("NOTFOUND")
    })
}

fn link_static_deps(target_os: &str, build_dir: &Path) {
    let search_dirs = [
        build_dir.to_path_buf(),
        build_dir.join("Release"),
        build_dir.join("lib"),
        build_dir.join("lib/Release"),
        build_dir.join("_deps/qvac_ggml-build/src"),
        build_dir.join("_deps/qvac_ggml-build/src/Release"),
    ];
    for name in ["whisper", "avf_webrtc_ap", "ggml", "ggml-cpu", "ggml-base"] {
        link_optional_static(name, &search_dirs, target_os);
    }

    if target_os == "windows" {
        println!("cargo:rustc-link-lib=dylib=winhttp");
        println!("cargo:rustc-link-lib=dylib=winmm");
    } else {
        match target_os {
            "macos" | "ios" => println!("cargo:rustc-link-lib=dylib=c++"),
            "linux" | "android" => {
                println!("cargo:rustc-link-lib=dylib=stdc++");
                println!("cargo:rustc-link-lib=dylib=dl");
                println!("cargo:rustc-link-lib=dylib=pthread");
                println!("cargo:rustc-link-lib=dylib=m");
                if cmake_cache_has_openmp(build_dir) {
                    println!("cargo:rustc-link-lib=dylib=gomp");
                }
            }
            _ => {}
        }
    }
}

fn build_from_vendor_cmake(manifest_dir: &Path, target_os: &str) -> (PathBuf, PathBuf) {
    let vendor_dir = manifest_dir.join("vendor");
    if !vendor_dir.join("CMakeLists.txt").is_file() {
        panic!(
            "Could not locate assistvoxflow native library and no vendored CMakeLists.txt found. \
             Build with CMake (-DAVF_BUILD_SHARED=ON), set ASSISTVOXFLOW_LIB_DIR, \
             or stage the crate with tools/package_rust_crates.py."
        );
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let build_dir = out_dir.join("avf_core_build");

    let status = Command::new("cmake")
        .arg("-S")
        .arg(&vendor_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DAVF_BUILD_SHARED=OFF")
        .arg("-DAVF_ENABLE_VULKAN=OFF")
        .arg("-DAVF_ENABLE_CUDA=OFF")
        .arg("-DAVF_NATIVE_CPU=OFF")
        .arg("-DAVF_ENABLE_CLI=OFF")
        .arg("-DAVF_ENABLE_NODE_BINDING=OFF")
        .arg("-DAVF_ENABLE_TESTS=OFF")
        .arg("-DCMAKE_POSITION_INDEPENDENT_CODE=ON")
        .status()
        .expect("failed to invoke cmake");
    assert!(status.success(), "cmake configure failed for assistvoxflow");

    let jobs = env::var("CMAKE_BUILD_PARALLEL_LEVEL")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 4))
                .unwrap_or(2)
        });

    let build_status = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--target")
        .arg("assistvoxflow")
        .arg("--parallel")
        .arg(jobs.to_string())
        .status()
        .expect("failed to invoke cmake --build");
    assert!(build_status.success(), "cmake build failed for assistvoxflow");

    let static_name = static_lib_name(target_os);
    let lib_dir = [
        build_dir.join("Release"),
        build_dir.join("lib/Release"),
        build_dir.join("lib"),
        build_dir.clone(),
    ]
    .into_iter()
    .find(|d| d.join(static_name).is_file())
    .unwrap_or_else(|| build_dir.clone());

    (lib_dir, build_dir)
}

fn main() {
    println!("cargo:rerun-if-env-changed=ASSISTVOXFLOW_LIB_DIR");
    println!("cargo:rerun-if-env-changed=DOCS_RS");

    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if let Ok(explicit) = env::var("ASSISTVOXFLOW_LIB_DIR") {
        let p = PathBuf::from(explicit);
        let (_, is_shared) = find_prebuilt_lib(&p, &target_os).unwrap_or((p.clone(), true));
        let canon = p.canonicalize().unwrap_or(p);
        println!("cargo:rustc-link-search=native={}", canon.display());
        if is_shared {
            #[cfg(unix)]
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", canon.display());
            println!("cargo:rustc-link-lib=assistvoxflow");
        } else {
            println!("cargo:rustc-link-lib=static=assistvoxflow");
            link_static_deps(&target_os, &canon);
        }
        return;
    }

    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(PathBuf::from);

    if let Some(root) = repo_root {
        let search_dirs = [
            root.join("build-cpu/lib"),
            root.join("build-cpu"),
            root.join("build/lib"),
            root.join("build"),
            root.join("build-vulkan/lib"),
            root.join("build-cuda/lib"),
        ];
        for dir in &search_dirs {
            if let Some((found, is_shared)) = find_prebuilt_lib(dir, &target_os) {
                let canon = found.canonicalize().unwrap_or(found);
                println!("cargo:rustc-link-search=native={}", canon.display());
                if is_shared {
                    #[cfg(unix)]
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", canon.display());
                    println!("cargo:rustc-link-lib=assistvoxflow");
                } else {
                    println!("cargo:rustc-link-lib=static=assistvoxflow");
                    link_static_deps(&target_os, &canon);
                }
                return;
            }
        }
    }

    let (lib_dir, build_dir) = build_from_vendor_cmake(&manifest_dir, &target_os);
    let lib_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let inc = manifest_dir.join("vendor/include");
    if inc.exists() {
        println!("cargo:include={}", inc.display());
    }
    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=assistvoxflow");
    link_static_deps(&target_os, &build_dir);
}
