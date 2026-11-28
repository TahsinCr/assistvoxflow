cmake_minimum_required(VERSION 3.20)
project(assistvoxflow VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_COLOR_DIAGNOSTICS ON)

# ----------------------------------------------------------------------------
# AssistVoxFlow Modular Build Options
# ----------------------------------------------------------------------------
option(AVF_ENABLE_STT      "Enable Whisper STT engine (via QVAC whisper.cpp)" ON)
option(AVF_ENABLE_TTS      "Enable Supertonic 3 TTS engine (via QVAC tts-cpp)" ON)
option(AVF_ENABLE_VAD      "Enable Silero VAD (via QVAC whisper.cpp)"          ON)
option(AVF_ENABLE_GTCRN    "Enable GTCRN neural denoiser (Phase 3)"             ON)
option(AVF_ENABLE_AEC3     "Enable WebRTC AEC3 (Phase 5)"                       ON)
option(AVF_ENABLE_AGC2     "Enable WebRTC AGC2 (Phase 5)"                       ON)
option(AVF_ENABLE_AUDIO_IO "Enable Miniaudio device I/O (Phase 4)"              ON)
option(AVF_ENABLE_VULKAN   "Enable Vulkan GPU backend in QVAC GGML"             ON)
option(AVF_ENABLE_CUDA     "Enable CUDA GPU backend in QVAC GGML"               OFF)
option(AVF_BUILD_SHARED    "Build assistvoxflow as a shared library"            OFF)
option(AVF_ENABLE_CLI      "Build assistvoxflow native CLI binary"              ON)
option(AVF_ENABLE_NODE_BINDING "Build Node.js N-API native addon"              ON)
option(AVF_ENABLE_TESTS    "Build AssistVoxFlow tests"                          ON)

# ----------------------------------------------------------------------------
# 1. Single QVAC GGML Infrastructure (v0.27.0)
# ----------------------------------------------------------------------------
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CUDA           ${AVF_ENABLE_CUDA}   CACHE BOOL "" FORCE)
set(GGML_VULKAN         ${AVF_ENABLE_VULKAN} CACHE BOOL "" FORCE)
# Keep NoBLAS default: QVAC Supertonic CPU runs 2.17x-6x faster without CBLAS
set(GGML_BLAS           OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE      ON  CACHE BOOL "" FORCE)

if (CMAKE_CROSSCOMPILING)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE ON  CACHE BOOL "" FORCE)
endif()

add_subdirectory(third_party/qvac-ggml EXCLUDE_FROM_ALL)
if (TARGET ggml-vulkan)
    target_include_directories(ggml-vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/qvac-ggml/vendor")
endif()

# ----------------------------------------------------------------------------
# 2. QVAC Whisper + Silero VAD (uses the single shared ggml target)
# ----------------------------------------------------------------------------
if (AVF_ENABLE_STT OR AVF_ENABLE_VAD)
    set(WHISPER_USE_SYSTEM_GGML ON  CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_IS_DEV    OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_PARAKEET  OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/whisper.cpp EXCLUDE_FROM_ALL)
endif()

# ----------------------------------------------------------------------------
# 3. QVAC Supertonic 3 TTS (pruned: Supertonic + shared helpers only, NoBLAS)
# ----------------------------------------------------------------------------
if (AVF_ENABLE_TTS)
    set(AVF_TTS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/qvac-speech/engines/tts")
    add_library(avf_supertonic STATIC
        "${AVF_TTS_ROOT}/src/supertonic_gguf.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_preprocess.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_vocoder.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_duration.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_text_encoder.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_vector_estimator.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_engine.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_pace.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_voice_json.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_chunker.cpp"
        "${AVF_TTS_ROOT}/src/supertonic_coreml_path.cpp"
        "${AVF_TTS_ROOT}/src/coreml_sidecar_path.cpp"
        "${AVF_TTS_ROOT}/src/backend_selection.cpp"
        "${AVF_TTS_ROOT}/src/sched_dispatch.cpp"
        "${AVF_TTS_ROOT}/src/conv_columns.cpp"
        "${AVF_TTS_ROOT}/src/attention_fallback.cpp"
        "${AVF_TTS_ROOT}/src/log.cpp"
        "${AVF_TTS_ROOT}/src/text_preprocess.cpp"
        "${AVF_TTS_ROOT}/src/voice_controls.cpp"
        "${AVF_TTS_ROOT}/src/voice_features.cpp"
        "${AVF_TTS_ROOT}/src/mel_extract_stft.cpp"
    )
    target_include_directories(avf_supertonic
        PUBLIC
            "${AVF_TTS_ROOT}/include"
        PRIVATE
            "${AVF_TTS_ROOT}/src"
    )
    target_link_libraries(avf_supertonic PUBLIC ggml)
    find_package(Threads REQUIRED)
    target_link_libraries(avf_supertonic PRIVATE Threads::Threads)
    find_package(OpenMP QUIET)
    if (OpenMP_CXX_FOUND)
        target_link_libraries(avf_supertonic PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# ----------------------------------------------------------------------------
# 4. AssistVoxFlow Unified Target (C99 ABI + Modular Engines)
# ----------------------------------------------------------------------------
set(AVF_CORE_SOURCES
    src/core/avf_error.cpp
    src/backend/avf_device_policy.cpp
    src/api/avf_c_api.cpp
    src/audio/avf_audio_io.cpp
    src/audio/avf_webrtc_ap.cpp
    src/pipeline/avf_session.cpp
)
if (AVF_ENABLE_STT)
    list(APPEND AVF_CORE_SOURCES
        src/models/avf_stt.cpp
        src/models/avf_stt_stream.cpp
        src/models/avf_balbal.cpp
    )
endif()
if (AVF_ENABLE_TTS)
    list(APPEND AVF_CORE_SOURCES src/models/avf_tts.cpp)
endif()
if (AVF_ENABLE_VAD)
    list(APPEND AVF_CORE_SOURCES src/models/avf_vad.cpp)
endif()
if (AVF_ENABLE_GTCRN)
    list(APPEND AVF_CORE_SOURCES
        third_party/gtcrn/src/framework/audio/utilities/gtcrn.cpp
        third_party/gtcrn/src/framework/audio/dsp.cpp
        third_party/gtcrn/src/framework/audio/fft.cpp
        third_party/gtcrn/src/framework/modules/activation_modules.cpp
        third_party/gtcrn/src/framework/modules/conv_modules.cpp
        third_party/gtcrn/src/framework/modules/linear_module.cpp
        third_party/gtcrn/src/framework/modules/norm_modules.cpp
        third_party/gtcrn/src/framework/modules/primitive_modules.cpp
        third_party/gtcrn/src/framework/modules/structural_modules.cpp
        src/models/avf_gtcrn_shim.cpp
        src/models/avf_denoiser.cpp
    )
endif()

if (AVF_BUILD_SHARED)
    add_library(assistvoxflow SHARED ${AVF_CORE_SOURCES})
    target_compile_definitions(assistvoxflow PRIVATE AVF_BUILD_SHARED)
else()
    add_library(assistvoxflow STATIC ${AVF_CORE_SOURCES})
endif()

target_include_directories(assistvoxflow
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(assistvoxflow PRIVATE ggml)
if (AVF_ENABLE_STT OR AVF_ENABLE_VAD)
    target_link_libraries(assistvoxflow PRIVATE whisper)
endif()
if (AVF_ENABLE_TTS)
    target_link_libraries(assistvoxflow PRIVATE avf_supertonic)
endif()

if (AVF_ENABLE_STT)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_STT)
endif()
if (AVF_ENABLE_TTS)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_TTS)
endif()
if (AVF_ENABLE_VAD)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_VAD)
endif()
if (AVF_ENABLE_GTCRN)
    target_include_directories(assistvoxflow PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gtcrn/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/qvac-speech/engines/tts/src"
    )
    set_source_files_properties(
        third_party/gtcrn/src/framework/modules/activation_modules.cpp
        third_party/gtcrn/src/framework/modules/conv_modules.cpp
        third_party/gtcrn/src/framework/modules/linear_module.cpp
        third_party/gtcrn/src/framework/modules/norm_modules.cpp
        third_party/gtcrn/src/framework/modules/primitive_modules.cpp
        third_party/gtcrn/src/framework/modules/structural_modules.cpp
        PROPERTIES COMPILE_FLAGS "-include ${CMAKE_CURRENT_SOURCE_DIR}/third_party/gtcrn/include/avf_ggml_compat.h"
    )
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_GTCRN)
endif()
if (AVF_ENABLE_AEC3 OR AVF_ENABLE_AGC2)
    add_subdirectory(third_party/webrtc-ap EXCLUDE_FROM_ALL)
    target_link_libraries(assistvoxflow PRIVATE avf_webrtc_ap)
    if (AVF_ENABLE_AEC3)
        target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AEC3)
    endif()
    if (AVF_ENABLE_AGC2)
        target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AGC2)
    endif()
endif()
if (AVF_ENABLE_AUDIO_IO)
    target_include_directories(assistvoxflow PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniaudio"
    )
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AUDIO_IO)
    if (UNIX AND NOT APPLE)
        find_package(Threads REQUIRED)
        target_link_libraries(assistvoxflow PRIVATE ${CMAKE_DL_LIBS} Threads::Threads m)
    endif()
endif()
if (AVF_ENABLE_VULKAN)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_VULKAN)
endif()
if (AVF_ENABLE_CUDA)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_CUDA)
endif()

# ----------------------------------------------------------------------------
# 5. Tests
# ----------------------------------------------------------------------------
if (AVF_ENABLE_TESTS)
    enable_testing()
    add_executable(avf_backend_smoke_test tests/backend_smoke_test.cpp)
    target_link_libraries(avf_backend_smoke_test PRIVATE assistvoxflow ggml whisper avf_supertonic)
    target_compile_definitions(avf_backend_smoke_test PRIVATE
        AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin"
    )
    add_test(NAME avf_backend_smoke_test COMMAND avf_backend_smoke_test)

    add_executable(avf_c_api_test tests/c_api_test.cpp)
    target_link_libraries(avf_c_api_test PRIVATE assistvoxflow)
    target_compile_definitions(avf_c_api_test PRIVATE
        AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin"
    )
    add_test(NAME avf_c_api_test COMMAND avf_c_api_test)

    add_executable(avf_session_test tests/session_test.cpp)
    target_link_libraries(avf_session_test PRIVATE assistvoxflow)
    target_compile_definitions(avf_session_test PRIVATE
        AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin"
    )
    add_test(NAME avf_session_test COMMAND avf_session_test)

    if (AVF_ENABLE_STT)
        add_executable(avf_balbal_stt_test tests/balbal_stt_test.cpp)
        target_link_libraries(avf_balbal_stt_test PRIVATE assistvoxflow)
        target_compile_definitions(avf_balbal_stt_test PRIVATE
            AVF_BALBAL_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/data/models/balbal-v2-manas-q8_0.gguf"
            AVF_BALBAL_TEST_WAV="${CMAKE_CURRENT_SOURCE_DIR}/data/audio/tts_supertonic-3-f16_cpu_tr_16k.wav"
        )
        add_test(NAME avf_balbal_stt_test COMMAND avf_balbal_stt_test)
    endif()

    if (AVF_ENABLE_GTCRN)
        add_executable(avf_gtcrn_denoiser_test tests/gtcrn_denoiser_test.cpp)
        target_link_libraries(avf_gtcrn_denoiser_test PRIVATE assistvoxflow)
        add_test(NAME avf_gtcrn_denoiser_test COMMAND avf_gtcrn_denoiser_test)
    endif()

    if (AVF_ENABLE_AUDIO_IO)
        add_executable(avf_audio_io_test tests/audio_io_test.cpp)
        target_link_libraries(avf_audio_io_test PRIVATE assistvoxflow)
        add_test(NAME avf_audio_io_test COMMAND avf_audio_io_test)
    endif()

    if (AVF_ENABLE_AEC3 AND AVF_ENABLE_AGC2)
        add_executable(avf_webrtc_ap_test tests/webrtc_ap_test.cpp)
        target_link_libraries(avf_webrtc_ap_test PRIVATE assistvoxflow)
        add_test(NAME avf_webrtc_ap_test COMMAND avf_webrtc_ap_test)
    endif()
endif()

if (AVF_ENABLE_CLI)
    add_executable(assistvoxflow_cli src/cli/main.cpp)
    set_target_properties(assistvoxflow_cli PROPERTIES OUTPUT_NAME assistvoxflow)
    target_link_libraries(assistvoxflow_cli PRIVATE assistvoxflow)
endif()

if (AVF_ENABLE_NODE_BINDING)
    add_subdirectory(bindings/node EXCLUDE_FROM_ALL)
endif()

# ----------------------------------------------------------------------------
# 6. Install Rules
# ----------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS assistvoxflow
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if (AVF_ENABLE_CLI)
    install(TARGETS assistvoxflow_cli
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
install(DIRECTORY include/assistvoxflow
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES LICENSE NOTICE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/assistvoxflow
)
