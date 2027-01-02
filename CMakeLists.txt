cmake_minimum_required(VERSION 3.20)
project(assistvoxflow VERSION 1.5.1 LANGUAGES C CXX)

include(GNUInstallDirs)
include(FetchContent)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_COLOR_DIAGNOSTICS ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
endif()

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
option(AVF_BACKEND_DL      "Build QVAC GGML backends as dynamically loaded plugins" OFF)
option(AVF_BUILD_SHARED    "Build assistvoxflow as a shared library"            OFF)
option(AVF_ENABLE_CLI      "Build assistvoxflow native CLI binary"              ON)
option(AVF_ENABLE_MODEL_DOWNLOAD "Enable platform-native HTTPS model downloads in C++ model_manager" ON)
option(AVF_USE_LINKED_CURL "Link directly against libcurl instead of dynamic dlopen on POSIX/Android" OFF)
option(AVF_ENABLE_NODE_BINDING "Build Node.js N-API native addon"              OFF)
option(AVF_NATIVE_CPU "Tune CPU code for the build machine"                    ON)
option(AVF_ENABLE_TESTS    "Build AssistVoxFlow tests"                          ON)

if (AVF_BACKEND_DL)
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(AVF_BUILD_SHARED  ON CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL   ON CACHE BOOL "" FORCE)
    set(AVF_NATIVE_CPU    OFF CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DIR  "" CACHE PATH "" FORCE)
endif()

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

if (AVF_ENABLE_VULKAN)
    find_package(SPIRV-Headers CONFIG QUIET)
    if (NOT SPIRV-Headers_FOUND)
        FetchContent_Declare(
            spirv_headers
            URL https://github.com/KhronosGroup/SPIRV-Headers/archive/ad9184e76a66b1001c29db9b0a3e87f646c64de0.tar.gz
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_GetProperties(spirv_headers)
        if (NOT spirv_headers_POPULATED)
            if (POLICY CMP0169)
                cmake_policy(SET CMP0169 OLD)
            endif()
            FetchContent_Populate(spirv_headers)
        endif()
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_spirv_headers_cfg/SPIRV-HeadersConfig.cmake"
            "if(NOT TARGET SPIRV-Headers::SPIRV-Headers)\n"
            "    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)\n"
            "    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES INTERFACE_INCLUDE_DIRECTORIES \"${spirv_headers_SOURCE_DIR}/include\")\n"
            "endif()\n"
            "set(SPIRV-Headers_FOUND TRUE)\n"
        )
        set(SPIRV-Headers_DIR "${CMAKE_CURRENT_BINARY_DIR}/_spirv_headers_cfg" CACHE PATH "" FORCE)
        set(GGML_VULKAN_SPIRV_INCLUDE_DIR "${spirv_headers_SOURCE_DIR}/include" CACHE PATH "" FORCE)
    endif()
endif()

if (CMAKE_CROSSCOMPILING)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE ${AVF_NATIVE_CPU} CACHE BOOL "" FORCE)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Deps.cmake")
avf_fetch_source_only(qvac_ggml AVF_QVAC_GGML_SRC)
add_subdirectory("${AVF_QVAC_GGML_SRC}/ggml" "${CMAKE_BINARY_DIR}/_deps/qvac_ggml-build" EXCLUDE_FROM_ALL)
if (TARGET ggml-vulkan)
    target_include_directories(ggml-vulkan PRIVATE "${AVF_QVAC_GGML_SRC}/vendor")
    if (TARGET SPIRV-Headers::SPIRV-Headers)
        target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
    elseif (DEFINED GGML_VULKAN_SPIRV_INCLUDE_DIR AND NOT "${GGML_VULKAN_SPIRV_INCLUDE_DIR}" STREQUAL "")
        target_include_directories(ggml-vulkan PRIVATE "${GGML_VULKAN_SPIRV_INCLUDE_DIR}")
    endif()
endif()

# ----------------------------------------------------------------------------
# 2. Internal Whisper + Silero VAD (pure GGML, uses the single shared ggml target)
# ----------------------------------------------------------------------------
if (AVF_ENABLE_STT OR AVF_ENABLE_VAD)
    add_library(whisper STATIC
        src/models/whisper/whisper.cpp
        src/models/whisper/whisper.h
        src/models/whisper/whisper_arch.h
        src/models/whisper/whisper_fit_memory.h
        src/models/whisper/whisper_logits_slice.h
    )
    target_include_directories(whisper PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/models/whisper")
    target_compile_definitions(whisper PRIVATE WHISPER_VERSION="1.9.4")
    if (CMAKE_CXX_BYTE_ORDER STREQUAL "BIG_ENDIAN")
        target_compile_definitions(whisper PRIVATE WHISPER_BIG_ENDIAN)
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(whisper PUBLIC ggml Threads::Threads)
endif()

# ----------------------------------------------------------------------------
# 3. AssistVoxFlow Unified Target (C99 ABI + Modular Engines)
# ----------------------------------------------------------------------------
set(_AVF_CATALOG_JSON "${CMAKE_CURRENT_SOURCE_DIR}/manifests/models.catalog.json")
set(_AVF_CATALOG_HDR "${CMAKE_CURRENT_BINARY_DIR}/generated/avf_catalog_embed.hpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_AVF_CATALOG_JSON}")
file(READ "${_AVF_CATALOG_JSON}" _AVF_CATALOG_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _AVF_CATALOG_BYTES "${_AVF_CATALOG_HEX}")
string(LENGTH "${_AVF_CATALOG_HEX}" _AVF_CATALOG_HEX_LEN)
math(EXPR _AVF_CATALOG_LEN "${_AVF_CATALOG_HEX_LEN} / 2")
file(WRITE "${_AVF_CATALOG_HDR}"
    "#pragma once\n"
    "#include <cstddef>\n"
    "static constexpr unsigned char kEmbeddedModelsCatalogBytes[] = {\n${_AVF_CATALOG_BYTES}\n};\n"
    "static inline const char * kEmbeddedModelsCatalogJson = reinterpret_cast<const char *>(kEmbeddedModelsCatalogBytes);\n"
    "static constexpr std::size_t kEmbeddedModelsCatalogJsonSize = ${_AVF_CATALOG_LEN}u;\n"
)

set(AVF_CORE_SOURCES
    src/core/error.cpp
    src/core/http_downloader.cpp
    src/core/model_manager.cpp
    src/backend/device_policy.cpp
    src/api/c_api.cpp
    src/api/model_defaults.cpp
    src/api/disabled_features.cpp
    src/audio/audio_io.cpp
    src/audio/webrtc_ap.cpp
    src/pipeline/session.cpp
)
if (AVF_ENABLE_STT)
    list(APPEND AVF_CORE_SOURCES
        src/models/stt.cpp
        src/models/stt_stream.cpp
        src/models/balbal/balbal_gguf.cpp
        src/models/balbal/balbal_mel.cpp
        src/models/balbal/balbal_decode.cpp
        src/models/balbal/balbal.cpp
    )
endif()
if (AVF_ENABLE_TTS)
    list(APPEND AVF_CORE_SOURCES
        src/models/supertonic/supertonic_gguf.cpp
        src/models/supertonic/supertonic_nets.cpp
        src/models/supertonic/supertonic.cpp
        src/models/tts.cpp
    )
endif()
if (AVF_ENABLE_VAD)
    list(APPEND AVF_CORE_SOURCES src/models/vad.cpp)
endif()
if (AVF_ENABLE_GTCRN)
    list(APPEND AVF_CORE_SOURCES
        src/models/gtcrn/framework/audio/utilities/gtcrn.cpp
        src/models/gtcrn/framework/audio/fft.cpp
        src/models/gtcrn/framework/modules/activation_modules.cpp
        src/models/gtcrn/framework/modules/conv_modules.cpp
        src/models/gtcrn/framework/modules/linear_module.cpp
        src/models/gtcrn/framework/modules/norm_modules.cpp
        src/models/gtcrn/framework/modules/primitive_modules.cpp
        src/models/gtcrn/framework/modules/structural_modules.cpp
        src/models/gtcrn/gtcrn_shim.cpp
        src/models/denoiser.cpp
    )
endif()

if (AVF_BUILD_SHARED)
    set(abi_header "${CMAKE_CURRENT_SOURCE_DIR}/include/assistvoxflow/types.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${abi_header}")
    foreach(part MAJOR MINOR PATCH)
        file(STRINGS "${abi_header}" abi_line REGEX "^#define AVF_ABI_VERSION_${part} [0-9]+$")
        if(NOT abi_line MATCHES " ([0-9]+)$")
            message(FATAL_ERROR "Missing ABI ${part} in ${abi_header}")
        endif()
        set(abi_${part} "${CMAKE_MATCH_1}")
    endforeach()
    add_library(assistvoxflow SHARED ${AVF_CORE_SOURCES})
    target_compile_definitions(assistvoxflow PRIVATE AVF_BUILD_SHARED INTERFACE AVF_USE_SHARED)
    set_target_properties(assistvoxflow PROPERTIES
        VERSION ${abi_MAJOR}.${abi_MINOR}.${abi_PATCH}
        SOVERSION ${abi_MAJOR}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES
    )
    if(WIN32)
        set_target_properties(assistvoxflow PROPERTIES RUNTIME_OUTPUT_NAME assistvoxflow-${abi_MAJOR})
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(assistvoxflow PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
else()
    add_library(assistvoxflow STATIC ${AVF_CORE_SOURCES})
endif()

target_include_directories(assistvoxflow
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(assistvoxflow PRIVATE ggml)
target_compile_definitions(assistvoxflow PRIVATE
    "AVF_CATALOG_EMBED_HEADER=\"${_AVF_CATALOG_HDR}\""
)
if(AVF_ENABLE_MODEL_DOWNLOAD)
    target_compile_definitions(assistvoxflow PRIVATE AVF_ENABLE_MODEL_DOWNLOAD)
    if(APPLE AND IOS)
        enable_language(OBJCXX)
        target_sources(assistvoxflow PRIVATE src/core/http_downloader_apple.mm)
        set_source_files_properties(src/core/http_downloader_apple.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
        target_compile_definitions(assistvoxflow PRIVATE AVF_USE_NSURLSESSION)
        target_link_libraries(assistvoxflow PRIVATE "-framework Foundation")
    elseif(AVF_USE_LINKED_CURL AND NOT WIN32)
        find_package(CURL REQUIRED)
        target_compile_definitions(assistvoxflow PRIVATE AVF_USE_LINKED_CURL)
        target_link_libraries(assistvoxflow PRIVATE CURL::libcurl)
    endif()
endif()
if(WIN32)
    target_compile_definitions(assistvoxflow PRIVATE NOMINMAX _USE_MATH_DEFINES)
    if(AVF_ENABLE_MODEL_DOWNLOAD)
        target_link_libraries(assistvoxflow PRIVATE winhttp)
    endif()
elseif(UNIX AND NOT APPLE)
    target_link_libraries(assistvoxflow PRIVATE ${CMAKE_DL_LIBS})
endif()
if (AVF_ENABLE_STT OR AVF_ENABLE_VAD)
    target_link_libraries(assistvoxflow PRIVATE whisper)
endif()
if (AVF_ENABLE_TTS)
    find_package(Threads REQUIRED)
    target_link_libraries(assistvoxflow PRIVATE Threads::Threads)
    find_package(OpenMP QUIET)
    if (OpenMP_CXX_FOUND)
        target_link_libraries(assistvoxflow PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_TTS)
endif()
if (AVF_ENABLE_STT)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_STT)
endif()
if (AVF_ENABLE_VAD)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_VAD)
endif()
if (AVF_ENABLE_GTCRN)
    target_include_directories(assistvoxflow PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/models/gtcrn/include"
    )
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_GTCRN)
endif()
if (AVF_ENABLE_AEC3 OR AVF_ENABLE_AGC2)
    avf_fetch_source_only(avf_webrtc_ap_src AVF_WEBRTC_AP_SRC)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/webrtc-ap.cmake")
    avf_add_webrtc_ap("${AVF_WEBRTC_AP_SRC}/webrtc")
    if (WIN32)
        # Keep Windows.h from pulling in WinSock 1 before WebRTC's WinSock 2 headers.
        target_compile_definitions(avf_webrtc_ap PUBLIC WIN32_LEAN_AND_MEAN)
        target_link_libraries(avf_webrtc_ap PRIVATE winmm)
    endif()
    if (MSVC)
        target_compile_features(avf_webrtc_ap PRIVATE cxx_std_20)
    endif()
    target_link_libraries(assistvoxflow PRIVATE avf_webrtc_ap)
    if (AVF_ENABLE_AEC3)
        target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AEC3)
    endif()
    if (AVF_ENABLE_AGC2)
        target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AGC2)
    endif()
endif()
if (AVF_ENABLE_AUDIO_IO)
    avf_fetch_source_only(miniaudio_src AVF_MINIAUDIO_SRC)
    target_include_directories(assistvoxflow PRIVATE "${AVF_MINIAUDIO_SRC}")
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_AUDIO_IO)
    if (UNIX AND NOT APPLE)
        find_package(Threads REQUIRED)
        target_link_libraries(assistvoxflow PRIVATE ${CMAKE_DL_LIBS} Threads::Threads m)
    endif()
endif()
if (AVF_ENABLE_VULKAN)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_VULKAN)
endif()
if (TARGET ggml-metal)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_METAL)
endif()
if (AVF_ENABLE_CUDA)
    target_compile_definitions(assistvoxflow PRIVATE AVF_HAS_CUDA)
endif()
if (AVF_BACKEND_DL)
    target_compile_definitions(assistvoxflow PRIVATE GGML_BACKEND_DL)
endif()

# ----------------------------------------------------------------------------
# 5. Tests
# ----------------------------------------------------------------------------
if (AVF_ENABLE_TESTS)
    enable_testing()
    set(AVF_TEST_WAV_TR "${CMAKE_CURRENT_SOURCE_DIR}/data/audio/tts_supertonic-3-f16_cpu_tr_16k.wav"
        CACHE FILEPATH "Turkish model test fixture")
    set(AVF_TEST_WAV_EN "${CMAKE_CURRENT_SOURCE_DIR}/data/audio/tts_supertonic-3-f16_cpu_en_16k.wav"
        CACHE FILEPATH "English model test fixture")
    add_executable(avf_c99_smoke_test tests/c99_smoke_test.c)
    set_target_properties(avf_c99_smoke_test PROPERTIES C_STANDARD 99 C_EXTENSIONS OFF)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(avf_c99_smoke_test PRIVATE -pedantic-errors)
    endif()
    target_link_libraries(avf_c99_smoke_test PRIVATE assistvoxflow)
    add_test(NAME avf_c99_smoke_test COMMAND avf_c99_smoke_test)
    add_executable(avf_backend_smoke_test tests/backend_smoke_test.cpp)
    target_include_directories(avf_backend_smoke_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(avf_backend_smoke_test PRIVATE assistvoxflow ggml)
    if (TARGET whisper)
        target_link_libraries(avf_backend_smoke_test PRIVATE whisper)
        target_compile_definitions(avf_backend_smoke_test PRIVATE AVF_TEST_HAS_WHISPER)
    endif()
    if (AVF_ENABLE_VAD)
        target_compile_definitions(avf_backend_smoke_test PRIVATE
            AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-silero-v6.2.0-ggml.bin"
        )
    endif()
    add_test(NAME avf_backend_smoke_test COMMAND avf_backend_smoke_test)

    add_executable(avf_c_api_test tests/c_api_test.cpp)
    target_link_libraries(avf_c_api_test PRIVATE assistvoxflow)
    target_compile_definitions(avf_c_api_test PRIVATE
        AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-silero-v6.2.0-ggml.bin"
    )
    foreach (feature STT TTS VAD GTCRN AEC3 AGC2 AUDIO_IO CUDA)
        target_compile_definitions(avf_c_api_test PRIVATE AVF_TEST_${feature}=$<BOOL:${AVF_ENABLE_${feature}}>)
    endforeach()
    add_test(NAME avf_c_api_test COMMAND avf_c_api_test)

    add_executable(avf_session_test tests/session_test.cpp)
    target_link_libraries(avf_session_test PRIVATE assistvoxflow)
    target_compile_definitions(avf_session_test PRIVATE
        AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-silero-v6.2.0-ggml.bin"
    )
    add_test(NAME avf_session_test COMMAND avf_session_test)

    add_executable(avf_mini_json_test tests/mini_json_test.cpp)
    target_include_directories(avf_mini_json_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME avf_mini_json_test COMMAND avf_mini_json_test)

    add_executable(avf_abi_1_5_test tests/abi_1_5_test.cpp)
    target_include_directories(avf_abi_1_5_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(avf_abi_1_5_test PRIVATE assistvoxflow)
    target_compile_definitions(avf_abi_1_5_test PRIVATE
        AVF_TEST_MODEL_DOWNLOAD=$<BOOL:${AVF_ENABLE_MODEL_DOWNLOAD}>
        AVF_TEST_AUDIO_PROC=$<OR:$<BOOL:${AVF_ENABLE_AEC3}>,$<BOOL:${AVF_ENABLE_AGC2}>>
    )
    if (AVF_ENABLE_VAD)
        target_compile_definitions(avf_abi_1_5_test PRIVATE
            AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-silero-v6.2.0-ggml.bin"
        )
    endif()
    add_test(NAME avf_abi_1_5_test COMMAND avf_abi_1_5_test)

    if (AVF_ENABLE_MODEL_DOWNLOAD)
        add_executable(avf_http_downloader_test
            tests/http_downloader_test.cpp
            src/core/http_downloader.cpp
        )
        target_include_directories(avf_http_downloader_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(avf_http_downloader_test PRIVATE assistvoxflow)
        if (WIN32)
            target_compile_definitions(avf_http_downloader_test PRIVATE NOMINMAX)
            target_link_libraries(avf_http_downloader_test PRIVATE winhttp ws2_32)
        elseif (APPLE AND IOS)
            target_sources(avf_http_downloader_test PRIVATE src/core/http_downloader_apple.mm)
            set_source_files_properties(src/core/http_downloader_apple.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
            target_compile_definitions(avf_http_downloader_test PRIVATE AVF_USE_NSURLSESSION)
            target_link_libraries(avf_http_downloader_test PRIVATE "-framework Foundation")
        elseif (UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(avf_http_downloader_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
            if (AVF_USE_LINKED_CURL)
                target_compile_definitions(avf_http_downloader_test PRIVATE AVF_USE_LINKED_CURL)
                target_link_libraries(avf_http_downloader_test PRIVATE CURL::libcurl)
            endif()
        endif()
        add_test(NAME avf_http_downloader_test COMMAND avf_http_downloader_test)
    endif()

    if (AVF_ENABLE_STT)
        add_executable(avf_balbal_mel_test tests/balbal_mel_test.cpp src/models/balbal/balbal_mel.cpp)
        target_include_directories(avf_balbal_mel_test PRIVATE include src)
        target_link_libraries(avf_balbal_mel_test PRIVATE whisper)
        add_test(NAME avf_balbal_mel_test COMMAND avf_balbal_mel_test)

        add_executable(avf_balbal_stt_test tests/balbal_stt_test.cpp)
        target_include_directories(avf_balbal_stt_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(avf_balbal_stt_test PRIVATE assistvoxflow)
        if (AVF_ENABLE_AUDIO_IO)
            target_compile_definitions(avf_balbal_stt_test PRIVATE
                AVF_BALBAL_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/data/models/balbal-v2-manas-q8_0.gguf"
                AVF_BALBAL_TEST_WAV="${AVF_TEST_WAV_TR}"
                AVF_BALBAL_TEST_WAV_EN="${AVF_TEST_WAV_EN}"
            )
            if (AVF_ENABLE_GTCRN)
                target_compile_definitions(avf_balbal_stt_test PRIVATE
                    AVF_SESSION_TEST_DENOISER="${CMAKE_CURRENT_SOURCE_DIR}/data/models/gtcrn_dns3.safetensors"
                )
            endif()
        endif()
        add_test(NAME avf_balbal_stt_test COMMAND avf_balbal_stt_test)

        add_executable(avf_whisper_stt_test tests/whisper_stt_test.cpp)
        target_link_libraries(avf_whisper_stt_test PRIVATE assistvoxflow whisper)
        if (AVF_ENABLE_VAD)
            target_compile_definitions(avf_whisper_stt_test PRIVATE
                AVF_SILERO_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-silero-v6.2.0-ggml.bin"
            )
        endif()
        if (AVF_ENABLE_AUDIO_IO)
            target_compile_definitions(avf_whisper_stt_test PRIVATE
                AVF_WHISPER_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/data/models/ggml-tiny.bin"
                AVF_WHISPER_TEST_WAV="${AVF_TEST_WAV_TR}"
            )
        endif()
        add_test(NAME avf_whisper_stt_test COMMAND avf_whisper_stt_test)
    endif()

    if (AVF_ENABLE_TTS)
        add_executable(avf_supertonic_tts_test tests/supertonic_tts_test.cpp)
        target_include_directories(avf_supertonic_tts_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(avf_supertonic_tts_test PRIVATE assistvoxflow)
        target_compile_definitions(avf_supertonic_tts_test PRIVATE
            AVF_SUPERTONIC_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/data/models/supertonic-3-q8_0.gguf"
        )
        add_test(NAME avf_supertonic_tts_test COMMAND avf_supertonic_tts_test)
    endif()

    if (AVF_ENABLE_GTCRN)
        add_executable(avf_gtcrn_denoiser_test tests/gtcrn_denoiser_test.cpp)
        target_link_libraries(avf_gtcrn_denoiser_test PRIVATE assistvoxflow)
        target_compile_definitions(avf_gtcrn_denoiser_test PRIVATE
            AVF_GTCRN_TEST_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/data/models/gtcrn_dns3.safetensors"
        )
        add_test(NAME avf_gtcrn_denoiser_test COMMAND avf_gtcrn_denoiser_test)
        set_tests_properties(avf_gtcrn_denoiser_test PROPERTIES RUN_SERIAL TRUE)
    endif()

    if (AVF_ENABLE_AUDIO_IO)
        add_executable(avf_audio_io_test tests/audio_io_test.cpp)
        target_include_directories(avf_audio_io_test PRIVATE src)
        target_link_libraries(avf_audio_io_test PRIVATE assistvoxflow)
        target_compile_definitions(avf_audio_io_test PRIVATE
            AVF_AUDIO_TEST_MP3="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/for-tests-mp3-silence.mp3"
        )
        add_test(NAME avf_audio_io_test COMMAND avf_audio_io_test)
    endif()

    if (AVF_ENABLE_AEC3 AND AVF_ENABLE_AGC2)
        add_executable(avf_webrtc_ap_test tests/webrtc_ap_test.cpp)
        target_link_libraries(avf_webrtc_ap_test PRIVATE assistvoxflow)
        add_test(NAME avf_webrtc_ap_test COMMAND avf_webrtc_ap_test)
        set_tests_properties(avf_webrtc_ap_test PROPERTIES RUN_SERIAL TRUE)
    endif()
endif()

if (AVF_ENABLE_CLI)
    add_executable(assistvoxflow_cli src/cli/main.cpp)
    set_target_properties(assistvoxflow_cli PROPERTIES OUTPUT_NAME assistvoxflow)
    target_link_libraries(assistvoxflow_cli PRIVATE assistvoxflow)
endif()

if (AVF_ENABLE_NODE_BINDING)
    add_subdirectory(bindings/node)
endif()

# ----------------------------------------------------------------------------
# 6. Install Rules
# ----------------------------------------------------------------------------
if(APPLE)
    set(AVF_INSTALL_ORIGIN "@loader_path")
elseif(UNIX)
    set(AVF_INSTALL_ORIGIN "$ORIGIN")
endif()
if(DEFINED AVF_INSTALL_ORIGIN)
    set_target_properties(assistvoxflow PROPERTIES INSTALL_RPATH "${AVF_INSTALL_ORIGIN};${AVF_INSTALL_ORIGIN}/../${CMAKE_INSTALL_LIBDIR};${AVF_INSTALL_ORIGIN}/../_libs")
endif()

set(AVF_EXPORT_ARGS)
if(AVF_BUILD_SHARED)
    list(APPEND AVF_EXPORT_ARGS EXPORT AssistVoxFlowTargets)
endif()
install(TARGETS assistvoxflow ${AVF_EXPORT_ARGS}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(AVF_BUILD_SHARED)
    include(CMakePackageConfigHelpers)
    set(AVF_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/AssistVoxFlow")
    configure_package_config_file(
        cmake/AssistVoxFlowConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/AssistVoxFlowConfig.cmake"
        INSTALL_DESTINATION "${AVF_CMAKE_INSTALL_DIR}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/AssistVoxFlowConfigVersion.cmake"
        COMPATIBILITY ExactVersion
    )
    install(EXPORT AssistVoxFlowTargets NAMESPACE avf:: DESTINATION "${AVF_CMAKE_INSTALL_DIR}")
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/AssistVoxFlowConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/AssistVoxFlowConfigVersion.cmake"
        DESTINATION "${AVF_CMAKE_INSTALL_DIR}"
    )
endif()

# Backend libraries built as shared modules are part of the native installation.
foreach(backend_target IN ITEMS ggml ggml-base ggml-cpu ggml-vulkan ggml-cuda ggml-metal)
    if(TARGET ${backend_target})
        get_target_property(backend_type ${backend_target} TYPE)
        if(backend_type MATCHES "^(SHARED|MODULE)_LIBRARY$")
            if(AVF_BACKEND_DL AND NOT backend_target MATCHES "^(ggml|ggml-base)$")
                add_dependencies(assistvoxflow ${backend_target})
            endif()
            if(DEFINED AVF_INSTALL_ORIGIN)
                set_target_properties(${backend_target} PROPERTIES INSTALL_RPATH "${AVF_INSTALL_ORIGIN}")
            endif()
            # GGML declares its public header paths relative to the vendored project root.
            get_target_property(backend_headers ${backend_target} PUBLIC_HEADER)
            if(backend_headers)
                set(absolute_backend_headers)
                foreach(backend_header IN LISTS backend_headers)
                    cmake_path(ABSOLUTE_PATH backend_header BASE_DIRECTORY "${AVF_QVAC_GGML_SRC}/ggml")
                    list(APPEND absolute_backend_headers "${backend_header}")
                endforeach()
                set_property(TARGET ${backend_target} PROPERTY PUBLIC_HEADER "${absolute_backend_headers}")
            endif()
            if(WIN32 AND backend_type STREQUAL "MODULE_LIBRARY")
                install(TARGETS ${backend_target}
                    LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR}
                    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
                )
            else()
                install(TARGETS ${backend_target}
                    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
                    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/assistvoxflow/ggml
                )
            endif()
        endif()
    endif()
endforeach()
if(AVF_ENABLE_CLI)
    if(DEFINED AVF_INSTALL_ORIGIN)
        set_target_properties(assistvoxflow_cli PROPERTIES
            INSTALL_RPATH "${AVF_INSTALL_ORIGIN}/../${CMAKE_INSTALL_LIBDIR};${AVF_INSTALL_ORIGIN}/../_libs")
    endif()
    install(TARGETS assistvoxflow_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(TARGET assistvoxflow_node)
    if(WIN32)
        set(AVF_NODE_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
    else()
        set(AVF_NODE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/assistvoxflow")
        if(DEFINED AVF_INSTALL_ORIGIN)
            set_target_properties(assistvoxflow_node PROPERTIES INSTALL_RPATH "${AVF_INSTALL_ORIGIN}/..;${AVF_INSTALL_ORIGIN}")
        endif()
    endif()
    install(TARGETS assistvoxflow_node
        LIBRARY DESTINATION "${AVF_NODE_INSTALL_DIR}"
        RUNTIME DESTINATION "${AVF_NODE_INSTALL_DIR}"
    )
endif()
install(DIRECTORY include/assistvoxflow DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(AVF_INSTALL_DATA_DIR "${CMAKE_INSTALL_DATADIR}/assistvoxflow")
install(FILES LICENSE NOTICE COPYRIGHT README.md CHANGELOG.md CONTRIBUTING.md SECURITY.md
    DESTINATION "${AVF_INSTALL_DATA_DIR}"
)
install(DIRECTORY docs DESTINATION "${AVF_INSTALL_DATA_DIR}")
install(FILES manifests/models.catalog.json DESTINATION "${AVF_INSTALL_DATA_DIR}/manifests")
install(DIRECTORY manifests/licenses DESTINATION "${AVF_INSTALL_DATA_DIR}/manifests")
