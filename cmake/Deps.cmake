include_guard(GLOBAL)
include(FetchContent)

# ----------------------------------------------------------------------------
# Pinned Third-Party Dependencies (no vendored sources in git)
# Mirrors AssistLexFlow's cmake/LlamaSource.cmake pattern.
# ----------------------------------------------------------------------------

set(AVF_QVAC_GGML_REVISION "9bc53fb4203230f13fa240012c955cde5f33ff15")
set(AVF_QVAC_GGML_SHA256   "fb2d3b1be08b55596ef0605ce008aa570f56bb679f3bb04f9824f72ff62291d0")
set(AVF_QVAC_GGML_ARCHIVE  "" CACHE FILEPATH "Optional local copy of the pinned qvac-fabric-llm.cpp archive")

set(AVF_WEBRTC_AP_VERSION  "d0569cfa50c1858ee279d77b3fc8870be6902441")
set(AVF_WEBRTC_AP_SHA256   "1dd02894eb5f6ad53f650e906312b00b2ae57d5271fd58381e4bd88e20ff7c68")
set(AVF_WEBRTC_AP_ARCHIVE  "" CACHE FILEPATH "Optional local copy of the pinned webrtc-audio-processing archive")

set(AVF_MINIAUDIO_VERSION  "0.11.24")
set(AVF_MINIAUDIO_SHA256   "3fdeb62a9387a3164e901475c663f5ab5c8318de268fd2c64af937c6a65980bd")
set(AVF_MINIAUDIO_ARCHIVE  "" CACHE FILEPATH "Optional local copy of the pinned miniaudio archive")

function(_avf_resolve_archive out_var default_url override_path)
    if(override_path)
        get_filename_component(_abs "${override_path}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
        set(${out_var} "${_abs}" PARENT_SCOPE)
    else()
        set(${out_var} "${default_url}" PARENT_SCOPE)
    endif()
endfunction()

function(avf_fetch_source_only name out_dir)
    if(POLICY CMP0169)
        cmake_policy(PUSH)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_GetProperties(${name})
    if(NOT ${name}_POPULATED)
        FetchContent_Populate(${name})
    endif()
    if(POLICY CMP0169)
        cmake_policy(POP)
    endif()
    set(${out_dir} "${${name}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

# 1. QVAC GGML (v0.27.0 subtree inside qvac-fabric-llm.cpp)
_avf_resolve_archive(_avf_qvac_url
    "https://codeload.github.com/tetherto/qvac-fabric-llm.cpp/tar.gz/${AVF_QVAC_GGML_REVISION}"
    "${AVF_QVAC_GGML_ARCHIVE}"
)
FetchContent_Declare(qvac_ggml
    URL "${_avf_qvac_url}"
    URL_HASH "SHA256=${AVF_QVAC_GGML_SHA256}"
    SOURCE_SUBDIR ggml
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

# 2. WebRTC Audio Processing (pinned upstream commit w/ abseil 2025+ support, built via cmake/webrtc-ap.cmake)
if(AVF_ENABLE_AEC3 OR AVF_ENABLE_AGC2)
    if(AVF_WEBRTC_AP_ARCHIVE)
        _avf_resolve_archive(_avf_webrtc_url "" "${AVF_WEBRTC_AP_ARCHIVE}")
        FetchContent_Declare(avf_webrtc_ap_src
            URL "${_avf_webrtc_url}"
            URL_HASH "SHA256=${AVF_WEBRTC_AP_SHA256}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
    else()
        FetchContent_Declare(avf_webrtc_ap_src
            GIT_REPOSITORY "https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing.git"
            GIT_TAG "${AVF_WEBRTC_AP_VERSION}"
            GIT_SUBMODULES ""
        )
    endif()
endif()

# 3. miniaudio (v0.11.24 header-only audio device I/O)
if(AVF_ENABLE_AUDIO_IO)
    _avf_resolve_archive(_avf_miniaudio_url
        "https://codeload.github.com/mackron/miniaudio/tar.gz/${AVF_MINIAUDIO_VERSION}"
        "${AVF_MINIAUDIO_ARCHIVE}"
    )
    FetchContent_Declare(miniaudio_src
        URL "${_avf_miniaudio_url}"
        URL_HASH "SHA256=${AVF_MINIAUDIO_SHA256}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
endif()
