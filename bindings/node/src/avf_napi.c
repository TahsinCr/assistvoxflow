#define NAPI_VERSION 8
#include <node_api.h>

#include "assistvoxflow/assistvoxflow.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

static void throw_avf_error(napi_env env, avf_status_t st) {
    const char * msg = avf_last_error();
    if (!msg || !msg[0]) msg = avf_status_string(st);
    char code_buf[16];
    snprintf(code_buf, sizeof(code_buf), "AVF_%d", (int)st);
    napi_throw_error(env, code_buf, msg ? msg : "AssistVoxFlow error");
}

static bool check_avf(napi_env env, avf_status_t st) {
    if (st == AVF_OK) return true;
    throw_avf_error(env, st);
    return false;
}

static char * dup_js_str(napi_env env, napi_value val) {
    napi_valuetype vt = napi_undefined;
    if (napi_typeof(env, val, &vt) != napi_ok || vt != napi_string) return NULL;
    size_t len = 0;
    napi_get_value_string_utf8(env, val, NULL, 0, &len);
    char * out = (char *)malloc(len + 1);
    if (out) napi_get_value_string_utf8(env, val, out, len + 1, &len);
    return out;
}

static bool get_float32_view(napi_env env, napi_value val, const float ** out_ptr, size_t * out_len) {
    bool is_typed = false;
    if (napi_is_typedarray(env, val, &is_typed) != napi_ok || !is_typed) {
        napi_throw_type_error(env, NULL, "Expected Float32Array");
        return false;
    }
    napi_typedarray_type ttype;
    size_t len = 0;
    void * data = NULL;
    if (napi_get_typedarray_info(env, val, &ttype, &len, &data, NULL, NULL) != napi_ok ||
        ttype != napi_float32_array) {
        napi_throw_type_error(env, NULL, "Expected Float32Array");
        return false;
    }
    *out_ptr = (const float *)data;
    *out_len = len;
    return true;
}

static napi_value make_float32_copy(napi_env env, const float * data, size_t count) {
    napi_value ab = NULL;
    void * ab_data = NULL;
    if (count > SIZE_MAX / sizeof(float) ||
        napi_create_arraybuffer(env, count * sizeof(float), &ab_data, &ab) != napi_ok) {
        napi_throw_error(env, NULL, "Could not allocate PCM buffer");
        return NULL;
    }
    if (count > 0 && data && ab_data) {
        memcpy(ab_data, data, count * sizeof(float));
    }
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_float32_array, count, ab, 0, &ta) != napi_ok) {
        napi_throw_error(env, NULL, "Could not create PCM view");
        return NULL;
    }
    return ta;
}

static void set_prop_bool(napi_env env, napi_value obj, const char * k, bool v) {
    napi_value val = NULL;
    napi_get_boolean(env, v, &val);
    napi_set_named_property(env, obj, k, val);
}

static void set_prop_i32(napi_env env, napi_value obj, const char * k, int32_t v) {
    napi_value val = NULL;
    napi_create_int32(env, v, &val);
    napi_set_named_property(env, obj, k, val);
}

static void set_prop_i64(napi_env env, napi_value obj, const char * k, int64_t v) {
    napi_value val = NULL;
    napi_create_int64(env, v, &val);
    napi_set_named_property(env, obj, k, val);
}

static void set_prop_f64(napi_env env, napi_value obj, const char * k, double v) {
    napi_value val = NULL;
    napi_create_double(env, v, &val);
    napi_set_named_property(env, obj, k, val);
}

static void set_prop_str(napi_env env, napi_value obj, const char * k, const char * v) {
    napi_value val = NULL;
    napi_create_string_utf8(env, v ? v : "", NAPI_AUTO_LENGTH, &val);
    napi_set_named_property(env, obj, k, val);
}

static bool get_opt_prop(napi_env env, napi_value obj, const char * k, napi_value * out) {
    bool has = false;
    if (napi_has_named_property(env, obj, k, &has) != napi_ok || !has) return false;
    if (napi_get_named_property(env, obj, k, out) != napi_ok) return false;
    napi_valuetype vt = napi_undefined;
    napi_typeof(env, *out, &vt);
    return vt != napi_undefined && vt != napi_null;
}

static int32_t opt_i32(napi_env env, napi_value obj, const char * k, int32_t def) {
    napi_value v = NULL;
    int32_t out = def;
    if (get_opt_prop(env, obj, k, &v)) napi_get_value_int32(env, v, &out);
    return out;
}

static double opt_f64(napi_env env, napi_value obj, const char * k, double def) {
    napi_value v = NULL;
    double out = def;
    if (get_opt_prop(env, obj, k, &v)) napi_get_value_double(env, v, &out);
    return out;
}

static bool opt_bool(napi_env env, napi_value obj, const char * k, bool def) {
    napi_value v = NULL;
    bool out = def;
    if (get_opt_prop(env, obj, k, &v)) napi_get_value_bool(env, v, &out);
    return out;
}

static char * opt_str(napi_env env, napi_value obj, const char * k) {
    napi_value v = NULL;
    if (!get_opt_prop(env, obj, k, &v)) return NULL;
    return dup_js_str(env, v);
}

static char * opt_str_nullable(napi_env env, napi_value obj, const char * k, bool * out_present) {
    *out_present = false;
    bool has = false;
    if (napi_has_named_property(env, obj, k, &has) != napi_ok || !has) return NULL;
    napi_value v = NULL;
    if (napi_get_named_property(env, obj, k, &v) != napi_ok) return NULL;
    napi_valuetype vt = napi_undefined;
    napi_typeof(env, v, &vt);
    if (vt == napi_undefined) return NULL;
    *out_present = true;
    if (vt == napi_null) {
        char * empty = (char *)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }
    char * s = dup_js_str(env, v);
    if (!s) *out_present = false;
    return s;
}

static int8_t opt_tribool(napi_env env, napi_value obj, const char * k) {
    napi_value v = NULL;
    if (!get_opt_prop(env, obj, k, &v)) return -1;
    bool b = false;
    if (napi_get_value_bool(env, v, &b) != napi_ok) return -1;
    return b ? 1 : 0;
}

static napi_value audio_buf_to_js(napi_env env, avf_audio_buffer_t * buf) {
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_value samples = make_float32_copy(env, buf->samples, buf->n_samples);
    if (!samples) {
        avf_audio_buffer_free(buf);
        return NULL;
    }
    napi_set_named_property(env, obj, "samples", samples);
    set_prop_i32(env, obj, "sampleRate", buf->sample_rate);
    set_prop_i32(env, obj, "channels", buf->channels);
    set_prop_f64(env, obj, "durationS", (double)buf->duration_s);
    avf_audio_buffer_free(buf);
    return obj;
}

static napi_value stt_result_to_js(napi_env env, const avf_stt_result_t * res) {
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    set_prop_str(env, obj, "text", res->text ? res->text : "");
    set_prop_str(env, obj, "language", res->language);
    napi_value segs = NULL;
    napi_create_array_with_length(env, res->n_segments, &segs);
    for (size_t i = 0; i < res->n_segments; ++i) {
        napi_value seg = NULL;
        napi_create_object(env, &seg);
        set_prop_i64(env, seg, "t0Ms", res->segments[i].t0_ms);
        set_prop_i64(env, seg, "t1Ms", res->segments[i].t1_ms);
        set_prop_str(env, seg, "text", res->segments[i].text ? res->segments[i].text : "");
        napi_set_element(env, segs, (uint32_t)i, seg);
    }
    napi_set_named_property(env, obj, "segments", segs);
    return obj;
}

typedef struct {
    void * h;
    size_t channels;
    bool busy;
} NodeHandleWrap;

static napi_value wrap_handle_with_channels(napi_env env, void * h, napi_finalize fin, size_t channels) {
    NodeHandleWrap * w = (NodeHandleWrap *)malloc(sizeof(NodeHandleWrap));
    if (!w) {
        napi_throw_error(env, NULL, "Could not allocate native handle");
        return NULL;
    }
    *w = (NodeHandleWrap){h, channels, false};
    napi_value ext = NULL;
    if (napi_create_external(env, w, fin, NULL, &ext) != napi_ok) {
        free(w);
        napi_throw_error(env, NULL, "Could not create native handle");
        return NULL;
    }
    return ext;
}

static napi_value wrap_handle(napi_env env, void * h, napi_finalize fin) {
    return wrap_handle_with_channels(env, h, fin, 0);
}

static NodeHandleWrap * unwrap_handle_wrapper(napi_env env, napi_value ext) {
    NodeHandleWrap * w = NULL;
    if (napi_get_value_external(env, ext, (void **)&w) != napi_ok || !w || !w->h) {
        napi_throw_error(env, NULL, "Handle has been closed");
        return NULL;
    }
    return w;
}

static void * unwrap_handle(napi_env env, napi_value ext) {
    NodeHandleWrap * w = unwrap_handle_wrapper(env, ext);
    return w ? w->h : NULL;
}

#define DEFINE_HANDLE_OPS(fin_name, js_free_name, c_type, free_fn) \
    static void fin_name(napi_env env, void * data, void * hint) { \
        (void)env; (void)hint; \
        NodeHandleWrap * w = (NodeHandleWrap *)data; \
        if (w) { if (w->h) free_fn((c_type *)w->h); free(w); } \
    } \
    static napi_value js_free_name(napi_env env, napi_callback_info info) { \
        size_t argc = 1; napi_value argv[1]; \
        napi_get_cb_info(env, info, &argc, argv, NULL, NULL); \
        NodeHandleWrap * w = NULL; \
        if (argc >= 1 && napi_get_value_external(env, argv[0], (void **)&w) == napi_ok && w && w->h) { \
            if (w->busy) { napi_throw_error(env, NULL, "Handle is in use"); return NULL; } \
            free_fn((c_type *)w->h); \
            w->h = NULL; \
        } \
        return NULL; \
    }

typedef struct {
    avf_resampler_t * h;
    size_t in_rate, out_rate;
    size_t in_channels, out_channels;
} NodeResamplerWrap;

static void fin_resampler(napi_env env, void * data, void * hint) {
    (void)env; (void)hint;
    NodeResamplerWrap * w = (NodeResamplerWrap *)data;
    if (w) {
        if (w->h) avf_resampler_free(w->h);
        free(w);
    }
}

DEFINE_HANDLE_OPS(fin_audio_proc, js_audio_proc_free, avf_audio_proc_t, avf_audio_proc_free)
DEFINE_HANDLE_OPS(fin_denoiser, js_denoiser_free, avf_denoiser_t, avf_denoiser_free)
DEFINE_HANDLE_OPS(fin_vad, js_vad_free, avf_vad_t, avf_vad_free)
DEFINE_HANDLE_OPS(fin_stt, js_stt_free, avf_stt_t, avf_stt_free)
DEFINE_HANDLE_OPS(fin_tts, js_tts_free, avf_tts_t, avf_tts_free)

static void * unwrap_ptr(napi_env env, napi_value ext) {
    void * ptr = NULL;
    if (napi_get_value_external(env, ext, &ptr) != napi_ok || !ptr) {
        napi_throw_error(env, NULL, "Handle has been closed");
        return NULL;
    }
    return ptr;
}

/* -------------------------------------------------------------------------- */
/* Discovery & Audio File Helpers                                             */
/* -------------------------------------------------------------------------- */

static napi_value js_capabilities(napi_env env, napi_callback_info info) {
    (void)info;
    avf_capabilities_t c = {0};
    c.struct_size = sizeof(c);
    if (!check_avf(env, avf_get_capabilities(&c))) return NULL;

    napi_value obj = NULL;
    napi_create_object(env, &obj);
    char ver[32];
    snprintf(ver, sizeof(ver), "%u.%u.%u",
             (c.abi_version >> 16) & 0xFFu,
             (c.abi_version >> 8) & 0xFFu,
             c.abi_version & 0xFFu);
    set_prop_str(env, obj, "abiVersion", ver);
    set_prop_bool(env, obj, "sttEnabled", c.stt_enabled);
    set_prop_bool(env, obj, "ttsEnabled", c.tts_enabled);
    set_prop_bool(env, obj, "vadEnabled", c.vad_enabled);
    set_prop_bool(env, obj, "gtcrnEnabled", c.gtcrn_enabled);
    set_prop_bool(env, obj, "aec3Enabled", c.aec3_enabled);
    set_prop_bool(env, obj, "agc2Enabled", c.agc2_enabled);
    set_prop_bool(env, obj, "audioIoEnabled", c.audio_io_enabled);
    set_prop_bool(env, obj, "vulkanEnabled", c.vulkan_enabled);
    set_prop_bool(env, obj, "cudaEnabled", c.cuda_enabled);
    set_prop_bool(env, obj, "metalEnabled", c.metal_enabled);
    set_prop_i32(env, obj, "deviceCount", (int32_t)c.device_count);
    return obj;
}

static napi_value js_abi_version(napi_env env, napi_callback_info info) {
    (void)info;
    napi_value out;
    napi_create_uint32(env, avf_abi_version(), &out);
    return out;
}

static napi_value js_list_devices(napi_env env, napi_callback_info info) {
    (void)info;
    size_t count = 0;
    if (!check_avf(env, avf_list_devices(NULL, 0, &count))) return NULL;
    napi_value arr = NULL;
    if (count == 0) {
        napi_create_array(env, &arr);
        return arr;
    }

    avf_device_info_t * devs = (avf_device_info_t *)calloc(count, sizeof(avf_device_info_t));
    if (!devs) {
        napi_throw_error(env, NULL, "Could not allocate device list");
        return NULL;
    }
    const size_t capacity = count;
    if (!check_avf(env, avf_list_devices(devs, capacity, &count))) { free(devs); return NULL; }
    if (count > capacity) count = capacity;

    if (napi_create_array_with_length(env, count, &arr) != napi_ok) {
        free(devs);
        napi_throw_error(env, NULL, "Could not create device list");
        return NULL;
    }
    for (size_t i = 0; i < count; ++i) {
        napi_value d = NULL;
        napi_create_object(env, &d);
        const char * tstr = "cpu";
        if (devs[i].type == AVF_DEVICE_NPU) tstr = "npu";
        else if (devs[i].type == AVF_DEVICE_GPU) tstr = "gpu";
        else if (devs[i].type == AVF_DEVICE_IGPU) tstr = "igpu";
        set_prop_i32(env, d, "index", devs[i].index);
        set_prop_i32(env, d, "vulkanIndex", devs[i].vulkan_index);
        set_prop_str(env, d, "type", tstr);
        set_prop_str(env, d, "name", devs[i].name);
        set_prop_str(env, d, "description", devs[i].description);
        set_prop_f64(env, d, "freeMemoryBytes", (double)devs[i].free_memory_bytes);
        set_prop_f64(env, d, "totalMemoryBytes", (double)devs[i].total_memory_bytes);
        napi_set_element(env, arr, (uint32_t)i, d);
    }
    free(devs);
    return arr;
}

static napi_value js_hardware_profile(napi_env env, napi_callback_info info) {
    (void)info;
    avf_hardware_profile_t p = {0};
    p.struct_size = sizeof(p);
    if (!check_avf(env, avf_get_hardware_profile(&p))) return NULL;

    const char * best = "cpu";
    if (p.best_device == AVF_DEVICE_NPU) best = "npu";
    else if (p.best_device == AVF_DEVICE_GPU) best = "gpu";
    else if (p.best_device == AVF_DEVICE_IGPU) best = "igpu";

    napi_value obj = NULL;
    napi_create_object(env, &obj);
    set_prop_str(env, obj, "bestDevice", best);
    set_prop_i32(env, obj, "vramMb", (int32_t)p.vram_mb);
    set_prop_i32(env, obj, "ramMb", (int32_t)p.ram_mb);
    set_prop_i32(env, obj, "cpuCores", (int32_t)p.cpu_cores);
    set_prop_bool(env, obj, "vulkanAvailable", p.vulkan_available);
    set_prop_bool(env, obj, "cudaAvailable", p.cuda_available);
    set_prop_bool(env, obj, "metalAvailable", p.metal_available);
    return obj;
}

static napi_value js_recommend_model(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc < 1) {
        napi_throw_error(env, NULL, "recommendModel requires kind");
        return NULL;
    }
    int32_t kind_i = 0;
    napi_get_value_int32(env, argv[0], &kind_i);
    char * model = argc >= 2 ? dup_js_str(env, argv[1]) : NULL;
    char * quant = argc >= 3 ? dup_js_str(env, argv[2]) : NULL;

    avf_model_spec_t spec = {0};
    spec.struct_size = sizeof(spec);
    avf_status_t st = avf_recommend_model(
        (avf_model_kind_t)kind_i,
        model ? model : "auto",
        quant ? quant : "auto",
        &spec);
    free(model);
    free(quant);
    if (!check_avf(env, st)) return NULL;

    const char * kind_s = "stt";
    if (spec.kind == AVF_MODEL_TTS) kind_s = "tts";
    else if (spec.kind == AVF_MODEL_VAD) kind_s = "vad";
    else if (spec.kind == AVF_MODEL_DENOISER) kind_s = "denoiser";

    napi_value obj = NULL;
    napi_create_object(env, &obj);
    set_prop_str(env, obj, "kind", kind_s);
    set_prop_str(env, obj, "name", spec.name);
    set_prop_str(env, obj, "quant", spec.quant);
    set_prop_str(env, obj, "filename", spec.filename);
    return obj;
}

static napi_value js_list_audio_devices(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    bool capture = true;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &capture);

    size_t count = 0;
    if (!check_avf(env, avf_audio_list_devices(capture, NULL, 0, &count))) return NULL;
    napi_value arr = NULL;
    if (count == 0) {
        napi_create_array(env, &arr);
        return arr;
    }

    avf_audio_device_info_t * devs = (avf_audio_device_info_t *)calloc(count, sizeof(avf_audio_device_info_t));
    if (!devs) {
        napi_throw_error(env, NULL, "Could not allocate device list");
        return NULL;
    }
    const size_t capacity = count;
    if (!check_avf(env, avf_audio_list_devices(capture, devs, capacity, &count))) { free(devs); return NULL; }
    if (count > capacity) count = capacity;
    if (napi_create_array_with_length(env, count, &arr) != napi_ok) {
        free(devs);
        napi_throw_error(env, NULL, "Could not create device list");
        return NULL;
    }
    for (size_t i = 0; i < count; ++i) {
        napi_value d = NULL;
        napi_create_object(env, &d);
        set_prop_i32(env, d, "index", devs[i].index);
        set_prop_bool(env, d, "isCapture", devs[i].is_capture);
        set_prop_bool(env, d, "isPlayback", devs[i].is_playback);
        set_prop_bool(env, d, "isDefault", devs[i].is_default);
        set_prop_bool(env, d, "isLoopback", devs[i].is_loopback);
        set_prop_str(env, d, "name", devs[i].name);
        napi_set_element(env, arr, (uint32_t)i, d);
    }
    free(devs);
    return arr;
}

static napi_value js_load_audio(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    char * path = argc >= 1 ? dup_js_str(env, argv[0]) : NULL;
    int32_t sr = 16000, ch = 1;
    if (argc >= 2) napi_get_value_int32(env, argv[1], &sr);
    if (argc >= 3) napi_get_value_int32(env, argv[2], &ch);
    avf_audio_buffer_t buf = {0};
    avf_status_t st = avf_audio_load_file(path, sr, ch, &buf);
    free(path);
    if (!check_avf(env, st)) return NULL;
    return audio_buf_to_js(env, &buf);
}

static napi_value js_save_wav(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value argv[4];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    char * path = argc >= 1 ? dup_js_str(env, argv[0]) : NULL;
    const float * ptr = NULL;
    size_t n = 0;
    if (argc < 3 || !get_float32_view(env, argv[1], &ptr, &n)) { free(path); return NULL; }
    int32_t sr = 16000, ch = 1;
    napi_get_value_int32(env, argv[2], &sr);
    if (argc >= 4) napi_get_value_int32(env, argv[3], &ch);
    avf_audio_buffer_t buf = { (float *)ptr, n, sr, ch, 0.0f };
    avf_status_t st = avf_audio_save_wav(path, &buf);
    free(path);
    check_avf(env, st);
    return NULL;
}

/* -------------------------------------------------------------------------- */
/* Resampler                                                                  */
/* -------------------------------------------------------------------------- */

static napi_value js_resampler_create(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_resampler_config_t cfg = avf_resampler_config_default();
    if (argc >= 1) {
        cfg.in_sample_rate = opt_i32(env, argv[0], "inSampleRate", cfg.in_sample_rate);
        cfg.out_sample_rate = opt_i32(env, argv[0], "outSampleRate", cfg.out_sample_rate);
        cfg.in_channels = opt_i32(env, argv[0], "inChannels", cfg.in_channels);
        cfg.out_channels = opt_i32(env, argv[0], "outChannels", cfg.out_channels);
        cfg.quality = (avf_resample_quality_t)opt_i32(env, argv[0], "quality", (int32_t)cfg.quality);
    }
    avf_resampler_t * h = NULL;
    if (!check_avf(env, avf_resampler_create(&cfg, &h))) return NULL;
    NodeResamplerWrap * w = (NodeResamplerWrap *)malloc(sizeof(NodeResamplerWrap));
    if (!w) {
        avf_resampler_free(h);
        napi_throw_error(env, NULL, "Could not allocate resampler handle");
        return NULL;
    }
    *w = (NodeResamplerWrap){h, cfg.in_sample_rate, cfg.out_sample_rate, cfg.in_channels, cfg.out_channels};
    napi_value ext = NULL;
    if (napi_create_external(env, w, fin_resampler, NULL, &ext) != napi_ok) {
        fin_resampler(env, w, NULL);
        napi_throw_error(env, NULL, "Could not create resampler handle");
        return NULL;
    }
    return ext;
}

static napi_value js_resampler_process(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 2) {
        napi_throw_type_error(env, NULL, "Expected resampler handle and Float32Array");
        return NULL;
    }
    NodeResamplerWrap * w = (NodeResamplerWrap *)unwrap_ptr(env, argv[0]);
    if (!w || !w->h) return NULL;
    const float * ptr = NULL;
    size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    if (n % w->in_channels != 0) {
        napi_throw_range_error(env, NULL, "PCM length must be a multiple of input channels");
        return NULL;
    }
    if (n == 0) return make_float32_copy(env, NULL, 0);
    const size_t frames = n / w->in_channels;
    const size_t max_frames = SIZE_MAX / sizeof(float) / w->out_channels;
    if (frames > SIZE_MAX / w->out_rate || max_frames < 128 ||
        frames * w->out_rate / w->in_rate > max_frames - 128) {
        napi_throw_range_error(env, NULL, "Resampler output is too large");
        return NULL;
    }
    const size_t cap = frames * w->out_rate / w->in_rate + 128;
    float * out = (float *)malloc(cap * w->out_channels * sizeof(float));
    if (!out) {
        napi_throw_error(env, NULL, "Could not allocate resampler output");
        return NULL;
    }
    size_t written = 0;
    avf_status_t st = avf_resampler_process(w->h, ptr, frames, out, cap, &written);
    if (!check_avf(env, st)) { free(out); return NULL; }
    napi_value res = make_float32_copy(env, out, written * w->out_channels);
    free(out);
    return res;
}

static napi_value js_resampler_flush(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 1) {
        napi_throw_type_error(env, NULL, "Expected resampler handle");
        return NULL;
    }
    NodeResamplerWrap * w = (NodeResamplerWrap *)unwrap_ptr(env, argv[0]);
    if (!w || !w->h) return NULL;
    const uint64_t needed = 16u * (uint64_t)w->out_rate / w->in_rate + 1u;
    if (needed > SIZE_MAX / sizeof(float) / w->out_channels) {
        napi_throw_range_error(env, NULL, "Resampler output is too large");
        return NULL;
    }
    const size_t cap = (size_t)needed;
    float * out = (float *)malloc(cap * w->out_channels * sizeof(float));
    if (!out) {
        napi_throw_error(env, NULL, "Could not allocate resampler output");
        return NULL;
    }
    size_t written = 0;
    const avf_status_t status = avf_resampler_flush(w->h, out, cap, &written);
    napi_value res = check_avf(env, status)
        ? make_float32_copy(env, out, written * w->out_channels) : NULL;
    free(out);
    return res;
}

static napi_value js_resampler_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected a native handle"); return NULL; }
    NodeResamplerWrap * wrapper = (NodeResamplerWrap *)unwrap_ptr(env, argv[0]);
    if (!wrapper || !wrapper->h) return NULL;
    avf_resampler_reset(wrapper->h);
    napi_value out;
    napi_get_undefined(env, &out);
    return out;
}

static napi_value js_audio_proc_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected a native handle"); return NULL; }
    avf_audio_proc_t * handle = (avf_audio_proc_t *)unwrap_handle(env, argv[0]);
    if (!handle) return NULL;
    if (!check_avf(env, avf_audio_proc_reset(handle))) return NULL;
    napi_value out;
    napi_get_undefined(env, &out);
    return out;
}

static napi_value js_denoiser_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected a native handle"); return NULL; }
    avf_denoiser_t * handle = (avf_denoiser_t *)unwrap_handle(env, argv[0]);
    if (!handle) return NULL;
    if (!check_avf(env, avf_denoiser_reset(handle))) return NULL;
    napi_value out;
    napi_get_undefined(env, &out);
    return out;
}

static napi_value js_vad_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected a native handle"); return NULL; }
    avf_vad_t * handle = (avf_vad_t *)unwrap_handle(env, argv[0]);
    if (!handle) return NULL;
    if (!check_avf(env, avf_vad_reset(handle))) return NULL;
    napi_value out;
    napi_get_undefined(env, &out);
    return out;
}

static napi_value js_audio_proc_set_delay(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    int32_t delay;
    if (argc != 2 || napi_get_value_int32(env, argv[1], &delay) != napi_ok) {
        napi_throw_type_error(env, NULL, "Expected an audio processor handle and delay");
        return NULL;
    }
    avf_audio_proc_t * handle = (avf_audio_proc_t *)unwrap_handle(env, argv[0]);
    if (!handle || !check_avf(env, avf_audio_proc_set_stream_delay_ms(handle, delay))) return NULL;
    napi_value out;
    napi_get_undefined(env, &out);
    return out;
}

static napi_value js_resampler_free(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    void * data = NULL;
    if (napi_get_value_external(env, argv[0], &data) == napi_ok && data) {
        NodeResamplerWrap * w = (NodeResamplerWrap *)data;
        if (w->h) {
            avf_resampler_free(w->h);
            w->h = NULL;
        }
    }
    return NULL;
}

/* -------------------------------------------------------------------------- */
/* AudioProcessor (AEC3 + AGC2 + HPF)                                         */
/* -------------------------------------------------------------------------- */

static napi_value js_audio_proc_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_audio_proc_config_t cfg = avf_audio_proc_config_default();
    if (argc >= 1) {
        cfg.sample_rate = opt_i32(env, argv[0], "sampleRate", cfg.sample_rate);
        cfg.channels = opt_i32(env, argv[0], "channels", cfg.channels);
        cfg.enable_aec3 = opt_bool(env, argv[0], "aec3", cfg.enable_aec3);
        cfg.enable_agc2 = opt_bool(env, argv[0], "agc2", cfg.enable_agc2);
        cfg.enable_high_pass_filter = opt_bool(env, argv[0], "highPassFilter", cfg.enable_high_pass_filter);
        cfg.stream_delay_ms = opt_i32(env, argv[0], "streamDelayMs", cfg.stream_delay_ms);
        cfg.agc2_fixed_gain_db = (float)opt_f64(env, argv[0], "agc2FixedGainDb", cfg.agc2_fixed_gain_db);
        cfg.agc2_headroom_db = (float)opt_f64(env, argv[0], "agc2HeadroomDb", cfg.agc2_headroom_db);
        cfg.agc2_max_gain_db = (float)opt_f64(env, argv[0], "agc2MaxGainDb", cfg.agc2_max_gain_db);
        cfg.agc2_initial_gain_db = (float)opt_f64(env, argv[0], "agc2InitialGainDb", cfg.agc2_initial_gain_db);
    }
    avf_audio_proc_t * h = NULL;
    if (!check_avf(env, avf_audio_proc_create(&cfg, &h))) return NULL;
    napi_value ext = wrap_handle_with_channels(env, h, fin_audio_proc, cfg.channels);
    if (!ext) avf_audio_proc_free(h);
    return ext;
}

static NodeHandleWrap * audio_proc_input(napi_env env, napi_callback_info info,
                                         const float ** ptr, size_t * frames) {
    size_t argc = 2; napi_value argv[2];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 2) {
        napi_throw_type_error(env, NULL, "Expected audio processor handle and Float32Array");
        return NULL;
    }
    NodeHandleWrap * w = unwrap_handle_wrapper(env, argv[0]);
    if (!w) return NULL;
    size_t n = 0;
    if (!get_float32_view(env, argv[1], ptr, &n)) return NULL;
    if (!w->channels || n % w->channels != 0) {
        napi_throw_range_error(env, NULL, "PCM length must be a multiple of audio processor channels");
        return NULL;
    }
    *frames = n / w->channels;
    return w;
}

static napi_value js_audio_proc_analyze_render(napi_env env, napi_callback_info info) {
    const float * ptr = NULL;
    size_t frames = 0;
    NodeHandleWrap * w = audio_proc_input(env, info, &ptr, &frames);
    if (w) check_avf(env, avf_audio_proc_analyze_render(w->h, ptr, frames));
    return NULL;
}

static napi_value js_audio_proc_process_capture(napi_env env, napi_callback_info info) {
    const float * ptr = NULL;
    size_t frames = 0;
    NodeHandleWrap * w = audio_proc_input(env, info, &ptr, &frames);
    if (!w) return NULL;
    const size_t n = frames * w->channels;
    napi_value buffer = NULL;
    void * out = NULL;
    if (napi_create_arraybuffer(env, n * sizeof(float), &out, &buffer) != napi_ok) {
        napi_throw_error(env, NULL, "Could not allocate capture output");
        return NULL;
    }
    if (!check_avf(env, avf_audio_proc_process_capture(w->h, ptr, frames, out))) return NULL;
    napi_value res = NULL;
    if (napi_create_typedarray(env, napi_float32_array, n, buffer, 0, &res) != napi_ok) {
        napi_throw_error(env, NULL, "Could not create capture output");
        return NULL;
    }
    return res;
}

/* -------------------------------------------------------------------------- */
/* Denoiser & VAD                                                             */
/* -------------------------------------------------------------------------- */

static napi_value js_denoiser_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_denoiser_config_t cfg = avf_denoiser_config_default();
    char * mp = argc >= 1 ? opt_str(env, argv[0], "modelPath") : NULL;
    cfg.model_path = mp;
    if (argc >= 1) cfg.threads = opt_i32(env, argv[0], "threads", cfg.threads);
    avf_denoiser_t * h = NULL;
    avf_status_t st = avf_denoiser_create(&cfg, &h);
    free(mp);
    if (!check_avf(env, st)) return NULL;
    napi_value ext = wrap_handle(env, h, fin_denoiser);
    if (!ext) avf_denoiser_free(h);
    return ext;
}

static napi_value js_denoiser_process_pcm(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 2) return NULL;
    avf_denoiser_t * h = (avf_denoiser_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    const float * ptr = NULL; size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    if (n > 16 * 16000) {
        napi_throw_range_error(env, NULL, "GTCRN accepts up to 16 seconds per call");
        return NULL;
    }
    size_t cap = n + 256, written = 0;
    void * out = NULL;
    napi_value buffer, result;
    if (napi_create_arraybuffer(env, cap * sizeof(float), &out, &buffer) != napi_ok) return NULL;
    if (!check_avf(env, avf_denoiser_process_pcm(h, ptr, n, (float *)out, cap, &written))) return NULL;
    if (napi_create_typedarray(env, napi_float32_array, written, buffer, 0, &result) != napi_ok) return NULL;
    return result;
}

static napi_value js_denoiser_flush_pcm(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 1) return NULL;
    avf_denoiser_t * h = (avf_denoiser_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    float out[512];
    size_t written = 0;
    if (!check_avf(env, avf_denoiser_flush_pcm(h, out, sizeof(out) / sizeof(out[0]), &written))) return NULL;
    return make_float32_copy(env, out, written);
}

static napi_value js_denoiser_denoise_offline(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_denoiser_t * h = (avf_denoiser_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    const float * ptr = NULL; size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    if (n == 0) return make_float32_copy(env, NULL, 0);
    avf_audio_buffer_t buf = {0};
    if (!check_avf(env, avf_denoiser_denoise_offline(h, ptr, n, &buf))) return NULL;
    napi_value out = make_float32_copy(env, buf.samples, buf.n_samples);
    avf_audio_buffer_free(&buf);
    return out;
}

static napi_value js_vad_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_vad_config_t cfg = avf_vad_config_default();
    char * mp = argc >= 1 ? opt_str(env, argv[0], "modelPath") : NULL;
    cfg.model_path = mp;
    if (argc >= 1) {
        cfg.threshold = (float)opt_f64(env, argv[0], "threshold", cfg.threshold);
        cfg.threads = opt_i32(env, argv[0], "threads", cfg.threads);
    }
    avf_vad_t * h = NULL;
    avf_status_t st = avf_vad_create(&cfg, &h);
    free(mp);
    if (!check_avf(env, st)) return NULL;
    napi_value ext = wrap_handle(env, h, fin_vad);
    if (!ext) avf_vad_free(h);
    return ext;
}

static napi_value js_vad_detect(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_vad_t * h = (avf_vad_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    const float * ptr = NULL; size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    bool speech = false;
    if (!check_avf(env, avf_vad_detect(h, ptr, n, &speech))) return NULL;
    napi_value res = NULL;
    napi_get_boolean(env, speech, &res);
    return res;
}

/* -------------------------------------------------------------------------- */
/* STT & TTS                                                                  */
/* -------------------------------------------------------------------------- */

static void parse_stt_sub_options(napi_env env, napi_value obj, avf_stt_config_t * cfg, char ** out_prompt) {
    napi_value w_obj = NULL, b_obj = NULL;
    napi_value w_src = get_opt_prop(env, obj, "whisper", &w_obj) ? w_obj : obj;
    *out_prompt = opt_str(env, w_src, "initialPrompt");
    if (!*out_prompt && w_src != obj) *out_prompt = opt_str(env, obj, "initialPrompt");
    if (*out_prompt) cfg->whisper.initial_prompt = *out_prompt;
    cfg->whisper.translate = opt_bool(env, w_src, "translate", cfg->whisper.translate);
    cfg->whisper.flash_attn = opt_bool(env, w_src, "flashAttn", cfg->whisper.flash_attn);
    cfg->whisper.beam_size = opt_i32(env, w_src, "beamSize", cfg->whisper.beam_size);
    cfg->whisper.no_timestamps = opt_bool(env, w_src, "noTimestamps", cfg->whisper.no_timestamps);
    cfg->whisper.suppress_blank = opt_bool(env, w_src, "suppressBlank", cfg->whisper.suppress_blank);

    napi_value b_src = get_opt_prop(env, obj, "balbal", &b_obj) ? b_obj : obj;
    cfg->balbal.blank_bias = (float)opt_f64(env, b_src, "blankBias", cfg->balbal.blank_bias);
    cfg->balbal.itn = opt_bool(env, b_src, "itn", cfg->balbal.itn);
    cfg->balbal.low_memory_idle = opt_bool(env, b_src, "lowMemoryIdle", cfg->balbal.low_memory_idle);
    cfg->balbal.turkish_prefix_search = opt_bool(env, b_src, "turkishPrefixSearch", cfg->balbal.turkish_prefix_search);
}

static napi_value js_stt_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_config_t cfg = avf_stt_config_default();
    char * mp = argc >= 1 ? opt_str(env, argv[0], "modelPath") : NULL;
    char * lang = argc >= 1 ? opt_str(env, argv[0], "language") : NULL;
    char * prompt = NULL;
    cfg.model_path = mp;
    if (lang) cfg.language = lang;
    if (argc >= 1) {
        cfg.backend = (avf_backend_mode_t)opt_i32(env, argv[0], "backend", (int32_t)cfg.backend);
        cfg.device_index = opt_i32(env, argv[0], "deviceIndex", cfg.device_index);
        cfg.threads = opt_i32(env, argv[0], "threads", cfg.threads);
        cfg.temperature = (float)opt_f64(env, argv[0], "temperature", cfg.temperature);
        parse_stt_sub_options(env, argv[0], &cfg, &prompt);
    }
    avf_stt_t * h = NULL;
    avf_status_t st = avf_stt_create(&cfg, &h);
    free(mp); free(lang); free(prompt);
    if (!check_avf(env, st)) return NULL;
    napi_value ext = wrap_handle(env, h, fin_stt);
    if (!ext) avf_stt_free(h);
    return ext;
}

static napi_value js_stt_transcribe_pcm(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_t * h = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    const float * ptr = NULL; size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    avf_stt_result_t res = {0};
    if (!check_avf(env, avf_stt_transcribe_pcm(h, ptr, n, &res))) return NULL;
    napi_value js = stt_result_to_js(env, &res);
    avf_stt_result_free(&res);
    return js;
}

static napi_value js_stt_transcribe_file(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_t * h = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    char * path = dup_js_str(env, argv[1]);
    avf_stt_result_t res = {0};
    avf_status_t st = avf_stt_transcribe_file(h, path, NULL, NULL, &res);
    free(path);
    if (!check_avf(env, st)) return NULL;
    napi_value js = stt_result_to_js(env, &res);
    avf_stt_result_free(&res);
    return js;
}

static napi_value js_stt_active_backend(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_t * h = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    napi_value out = NULL;
    const char * s = avf_stt_active_backend(h);
    napi_create_string_utf8(env, s ? s : "", NAPI_AUTO_LENGTH, &out);
    return out;
}

static napi_value js_stt_engine_name(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_t * h = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    napi_value out = NULL;
    const char * s = avf_stt_engine_name(h);
    napi_create_string_utf8(env, s ? s : "", NAPI_AUTO_LENGTH, &out);
    return out;
}

static napi_value js_stt_set_options(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_stt_t * h = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    avf_stt_runtime_options_t opts = avf_stt_runtime_options_default();
    char * lang = NULL;
    char * prompt = NULL;
    if (argc >= 2) {
        napi_valuetype vt = napi_undefined;
        napi_typeof(env, argv[1], &vt);
        if (vt == napi_object) {
            lang = opt_str(env, argv[1], "language");
            if (lang) opts.language = lang;
            opts.temperature = (float)opt_f64(env, argv[1], "temperature", opts.temperature);

            napi_value w_obj = NULL;
            if (get_opt_prop(env, argv[1], "whisper", &w_obj)) {
                int8_t tr = opt_tribool(env, w_obj, "translate");
                if (tr >= 0) opts.translate = tr;
                opts.beam_size = opt_i32(env, w_obj, "beamSize", opts.beam_size);
                bool has_wp = false;
                char * wp = opt_str_nullable(env, w_obj, "initialPrompt", &has_wp);
                if (has_wp && wp) { prompt = wp; opts.initial_prompt = prompt; }
                else free(wp);
                int8_t nt = opt_tribool(env, w_obj, "noTimestamps");
                if (nt >= 0) opts.no_timestamps = nt;
                int8_t sb = opt_tribool(env, w_obj, "suppressBlank");
                if (sb >= 0) opts.suppress_blank = sb;
            }
            napi_value b_obj = NULL;
            if (get_opt_prop(env, argv[1], "balbal", &b_obj)) {
                opts.balbal_blank_bias = (float)opt_f64(env, b_obj, "blankBias", opts.balbal_blank_bias);
                int8_t bi = opt_tribool(env, b_obj, "itn");
                if (bi >= 0) opts.balbal_itn = bi;
                int8_t bl = opt_tribool(env, b_obj, "lowMemoryIdle");
                if (bl >= 0) opts.balbal_low_memory_idle = bl;
            }
        }
    }
    avf_status_t st = avf_stt_set_options(h, &opts);
    free(lang);
    free(prompt);
    if (!check_avf(env, st)) return NULL;
    return NULL;
}

typedef struct {
    avf_stt_stream_t * stream;
    napi_env env;
    napi_value update;
} SttStreamBridge;

static void free_stt_stream_bridge(SttStreamBridge * bridge) {
    avf_stt_stream_free(bridge->stream);
    free(bridge);
}

DEFINE_HANDLE_OPS(fin_stt_stream, js_stt_stream_free, SttStreamBridge, free_stt_stream_bridge)

static void stt_stream_update(const char * confirmed, const char * partial, bool last, void * data) {
    SttStreamBridge * bridge = (SttStreamBridge *)data;
    napi_env env = bridge->env;
    if (!env) return;
    napi_create_object(env, &bridge->update);
    set_prop_str(env, bridge->update, "confirmed", confirmed);
    set_prop_str(env, bridge->update, "partial", partial);
    set_prop_bool(env, bridge->update, "isFinal", last);
}

static napi_value js_stt_stream_create(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc < 1) { napi_throw_type_error(env, NULL, "Expected an STT model"); return NULL; }
    avf_stt_t * stt = (avf_stt_t *)unwrap_handle(env, argv[0]);
    if (!stt) return NULL;
    SttStreamBridge * bridge = (SttStreamBridge *)calloc(1, sizeof(*bridge));
    if (!bridge) { napi_throw_error(env, NULL, "Could not allocate STT stream"); return NULL; }

    avf_stt_stream_config_t cfg = avf_stt_stream_config_default();
    if (argc == 2) {
        cfg.mode = (avf_stt_stream_mode_t)opt_i32(env, argv[1], "mode", cfg.mode);
        cfg.step_ms = opt_i32(env, argv[1], "stepMs", cfg.step_ms);
        cfg.max_window_ms = opt_i32(env, argv[1], "maxWindowMs", cfg.max_window_ms);
        cfg.timestamp_tail_frames = opt_i32(env, argv[1], "timestampTailFrames", cfg.timestamp_tail_frames);
        cfg.adaptive_final_refinement = opt_bool(env, argv[1], "adaptiveFinalRefinement", false);
    }
    cfg.on_transcript = stt_stream_update;
    cfg.user_data = bridge;
    if (!check_avf(env, avf_stt_stream_create(stt, &cfg, &bridge->stream))) {
        free(bridge);
        return NULL;
    }
    napi_value handle = wrap_handle(env, bridge, fin_stt_stream);
    if (!handle) free_stt_stream_bridge(bridge);
    return handle;
}

static napi_value js_stt_stream_push(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 2) { napi_throw_type_error(env, NULL, "Expected an STT stream and PCM"); return NULL; }
    SttStreamBridge * bridge = (SttStreamBridge *)unwrap_handle(env, argv[0]);
    if (!bridge) return NULL;
    const float * pcm = NULL;
    size_t length = 0;
    if (!get_float32_view(env, argv[1], &pcm, &length)) return NULL;
    bridge->env = env;
    bridge->update = NULL;
    avf_status_t status = avf_stt_stream_push_pcm(bridge->stream, pcm, length);
    bridge->env = NULL;
    napi_value update = bridge->update;
    bridge->update = NULL;
    if (!check_avf(env, status)) return NULL;
    if (!update) napi_get_null(env, &update);
    return update;
}

static napi_value js_stt_stream_flush(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected an STT stream"); return NULL; }
    SttStreamBridge * bridge = (SttStreamBridge *)unwrap_handle(env, argv[0]);
    if (!bridge) return NULL;
    avf_stt_result_t result = {0};
    if (!check_avf(env, avf_stt_stream_flush(bridge->stream, &result))) {
        avf_stt_result_free(&result);
        return NULL;
    }
    napi_value value = stt_result_to_js(env, &result);
    avf_stt_result_free(&result);
    return value;
}

static napi_value js_stt_stream_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc != 1) { napi_throw_type_error(env, NULL, "Expected an STT stream"); return NULL; }
    SttStreamBridge * bridge = (SttStreamBridge *)unwrap_handle(env, argv[0]);
    if (!bridge) return NULL;
    avf_stt_stream_reset(bridge->stream);
    return NULL;
}

static void parse_tts_config_options(napi_env env, napi_value options, avf_tts_config_t *cfg) {
    cfg->steps = opt_i32(env, options, "steps", cfg->steps);
    cfg->speed = (float)opt_f64(env, options, "speed", cfg->speed);
    cfg->seed = opt_i32(env, options, "seed", cfg->seed);
    cfg->threads = opt_i32(env, options, "threads", cfg->threads);
    cfg->stream_chunk_tokens = opt_i32(env, options, "streamChunkTokens", cfg->stream_chunk_tokens);
    cfg->stream_first_chunk_tokens = opt_i32(env, options, "streamFirstChunkTokens", cfg->stream_first_chunk_tokens);
    cfg->stream_min_chunk_tokens = opt_i32(env, options, "streamMinChunkTokens", cfg->stream_min_chunk_tokens);
    cfg->stream_chunk_tolerance_pct = opt_i32(env, options, "streamChunkTolerancePct", cfg->stream_chunk_tolerance_pct);
    cfg->stream_max_chunk_tokens = opt_i32(env, options, "streamMaxChunkTokens", cfg->stream_max_chunk_tokens);
    cfg->stream_adaptive = opt_bool(env, options, "streamAdaptive", cfg->stream_adaptive);
    cfg->prewarm = opt_bool(env, options, "prewarm", cfg->prewarm);
}

static napi_value js_tts_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_tts_config_t cfg = avf_tts_config_default();
    char * mp = argc >= 1 ? opt_str(env, argv[0], "modelPath") : NULL;
    char * voice = argc >= 1 ? opt_str(env, argv[0], "voice") : NULL;
    char * lang = argc >= 1 ? opt_str(env, argv[0], "language") : NULL;
    cfg.model_path = mp;
    if (voice) cfg.voice = voice;
    if (lang) cfg.language = lang;
    if (argc >= 1) {
        parse_tts_config_options(env, argv[0], &cfg);
        cfg.backend = (avf_backend_mode_t)opt_i32(env, argv[0], "backend", (int32_t)cfg.backend);
        cfg.device_index = opt_i32(env, argv[0], "deviceIndex", cfg.device_index);
    }
    avf_tts_t * h = NULL;
    avf_status_t st = avf_tts_create(&cfg, &h);
    free(mp); free(voice); free(lang);
    if (!check_avf(env, st)) return NULL;
    napi_value ext = wrap_handle(env, h, fin_tts);
    if (!ext) avf_tts_free(h);
    return ext;
}

static napi_value js_tts_active_backend(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_tts_t * h = (avf_tts_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    napi_value out = NULL;
    const char * s = avf_tts_active_backend(h);
    napi_create_string_utf8(env, s ? s : "", NAPI_AUTO_LENGTH, &out);
    return out;
}

static napi_value js_tts_set_options(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_tts_t * h = (avf_tts_t *)unwrap_handle(env, argv[0]);
    if (!h) return NULL;
    avf_tts_runtime_options_t opts = avf_tts_runtime_options_default();
    char * voice = NULL;
    char * lang = NULL;
    if (argc >= 2) {
        napi_valuetype vt = napi_undefined;
        napi_typeof(env, argv[1], &vt);
        if (vt == napi_object) {
            bool has_voice = false;
            voice = opt_str_nullable(env, argv[1], "voice", &has_voice);
            if (has_voice && voice) opts.voice = voice;
            lang = opt_str(env, argv[1], "language");
            if (lang) opts.language = lang;
            opts.steps = opt_i32(env, argv[1], "steps", opts.steps);
            opts.speed = (float)opt_f64(env, argv[1], "speed", opts.speed);
            opts.seed = opt_i32(env, argv[1], "seed", opts.seed);
            opts.stream_chunk_tokens = opt_i32(env, argv[1], "streamChunkTokens", opts.stream_chunk_tokens);
            opts.stream_first_chunk_tokens = opt_i32(env, argv[1], "streamFirstChunkTokens", opts.stream_first_chunk_tokens);
            opts.stream_min_chunk_tokens = opt_i32(env, argv[1], "streamMinChunkTokens", opts.stream_min_chunk_tokens);
            opts.stream_chunk_tolerance_pct = opt_i32(env, argv[1], "streamChunkTolerancePct", opts.stream_chunk_tolerance_pct);
            opts.stream_max_chunk_tokens = opt_i32(env, argv[1], "streamMaxChunkTokens", opts.stream_max_chunk_tokens);
            napi_value val_adapt = NULL;
            if (napi_get_named_property(env, argv[1], "streamAdaptive", &val_adapt) == napi_ok) {
                napi_valuetype at = napi_undefined;
                napi_typeof(env, val_adapt, &at);
                if (at == napi_boolean) {
                    bool b = false;
                    napi_get_value_bool(env, val_adapt, &b);
                    opts.stream_adaptive = b ? 1 : 0;
                } else if (at == napi_number) {
                    int32_t v = -1;
                    napi_get_value_int32(env, val_adapt, &v);
                    opts.stream_adaptive = v;
                }
            }
        }
    }
    avf_status_t st = avf_tts_set_options(h, &opts);
    free(voice);
    free(lang);
    if (!check_avf(env, st)) return NULL;
    return NULL;
}

typedef struct {
    napi_env env;
    napi_value cb;
    napi_value cancellation_poll;
    avf_tts_t * handle;
    bool callback_failed;
} NodeTtsStreamCtx;

static bool poll_tts_cancellation(void * user_data) {
    NodeTtsStreamCtx * ctx = user_data;
    napi_handle_scope scope = NULL;
    if (napi_open_handle_scope(ctx->env, &scope) != napi_ok) {
        ctx->callback_failed = true;
        return true;
    }
    napi_value receiver, result;
    bool cancel = false;
    ctx->callback_failed =
        napi_get_undefined(ctx->env, &receiver) != napi_ok ||
        napi_call_function(ctx->env, receiver, ctx->cancellation_poll, 0, NULL, &result) != napi_ok ||
        napi_get_value_bool(ctx->env, result, &cancel) != napi_ok;
    napi_close_handle_scope(ctx->env, scope);
    return ctx->callback_failed || cancel;
}

static void on_tts_stream_chunk(
    const float * samples,
    size_t n_samples,
    int32_t sample_rate,
    int32_t chunk_index,
    bool is_last,
    void * user_data) {
    NodeTtsStreamCtx * sctx = (NodeTtsStreamCtx *)user_data;
    if (!sctx || sctx->callback_failed) return;
    napi_handle_scope scope = NULL;
    if (napi_open_handle_scope(sctx->env, &scope) == napi_ok) {
        napi_value undef = NULL;
        napi_value argv[4];
        argv[0] = make_float32_copy(sctx->env, samples, n_samples);
        sctx->callback_failed =
            !argv[0] ||
            napi_get_undefined(sctx->env, &undef) != napi_ok ||
            napi_create_int32(sctx->env, sample_rate, &argv[1]) != napi_ok ||
            napi_create_int32(sctx->env, chunk_index, &argv[2]) != napi_ok ||
            napi_get_boolean(sctx->env, is_last, &argv[3]) != napi_ok ||
            napi_call_function(sctx->env, undef, sctx->cb, 4, argv, NULL) != napi_ok;
        napi_close_handle_scope(sctx->env, scope);
    } else {
        sctx->callback_failed = true;
    }
    if (sctx->callback_failed) avf_tts_cancel(sctx->handle);
}

static napi_value js_tts_synthesize_stream(napi_env env, napi_callback_info info) {
    size_t argc = 4; napi_value argv[4];
    napi_valuetype callback_type;
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 3 ||
        napi_typeof(env, argv[2], &callback_type) != napi_ok || callback_type != napi_function) {
        napi_throw_type_error(env, NULL, "Expected TTS handle, text and chunk callback");
        return NULL;
    }
    NodeHandleWrap * w = unwrap_handle_wrapper(env, argv[0]);
    if (!w) return NULL;
    if (w->busy) { napi_throw_error(env, NULL, "TTS synthesis is already running"); return NULL; }
    avf_tts_t * h = (avf_tts_t *)w->h;
    napi_value poll = NULL;
    if (argc > 3) {
        if (napi_typeof(env, argv[3], &callback_type) != napi_ok ||
            (callback_type != napi_function && callback_type != napi_undefined)) {
            napi_throw_type_error(env, NULL, "Expected a boolean cancellation callback");
            return NULL;
        }
        if (callback_type == napi_function) poll = argv[3];
    }
    char * text = dup_js_str(env, argv[1]);
    NodeTtsStreamCtx sctx = { env, argv[2], poll, h, false };
    w->busy = true;
    avf_status_t st = avf_tts_synthesize_stream_polled(h, text ? text : "", on_tts_stream_chunk,
                                                     poll ? poll_tts_cancellation : NULL, &sctx);
    w->busy = false;
    free(text);
    if (sctx.callback_failed) {
        bool pending = false;
        napi_is_exception_pending(env, &pending);
        if (!pending) napi_throw_error(env, NULL, "TTS stream callback failed");
        return NULL;
    }
    check_avf(env, st);
    return NULL;
}

static napi_value js_tts_cancel(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    avf_tts_t * h = (avf_tts_t *)unwrap_handle(env, argv[0]);
    if (h) avf_tts_cancel(h);
    return NULL;
}

static napi_value js_tts_synthesize(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 2) {
        napi_throw_type_error(env, NULL, "Expected TTS handle and text");
        return NULL;
    }
    NodeHandleWrap * w = unwrap_handle_wrapper(env, argv[0]);
    if (!w) return NULL;
    if (w->busy) { napi_throw_error(env, NULL, "TTS synthesis is already running"); return NULL; }
    avf_tts_t * h = (avf_tts_t *)w->h;
    char * text = dup_js_str(env, argv[1]);
    avf_audio_buffer_t buf = {0};
    avf_status_t st = avf_tts_synthesize(h, text, &buf);
    free(text);
    if (!check_avf(env, st)) return NULL;
    return audio_buf_to_js(env, &buf);
}

/* -------------------------------------------------------------------------- */
/* Session (Thread-Safe Callbacks)                                            */
/* -------------------------------------------------------------------------- */

/* The control marker has its own slot beyond the bounded data queue. */
enum { UTTERANCE_LIMIT = 16, UTTERANCE_QUEUE_CAPACITY = UTTERANCE_LIMIT + 1 };
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
typedef volatile long session_counter;
static long counter_add(session_counter *value, long delta) { return _InterlockedExchangeAdd(value, delta); }
static long counter_clear(session_counter *value) { return _InterlockedExchange(value, 0); }
#else
#include <stdatomic.h>
typedef atomic_long session_counter;
static long counter_add(session_counter *value, long delta) { return atomic_fetch_add(value, delta); }
static long counter_clear(session_counter *value) { return atomic_exchange(value, 0); }
#endif

typedef struct {
    session_counter pending;
    session_counter dropped;
} UtteranceQueueState;

static void free_utterance_state(napi_env env, void *data, void *hint) {
    (void)env; (void)hint;
    free(data);
}

typedef struct {
    avf_session_t * handle;
    napi_threadsafe_function tsfn_speech;
    napi_threadsafe_function tsfn_utterance;
    UtteranceQueueState *utterance_state;
    napi_threadsafe_function tsfn_partial;
    napi_threadsafe_function tsfn_vad;
    napi_threadsafe_function tsfn_error;
    bool stop_pending;
    napi_async_work speech_work;
} NodeSessionWrap;

typedef struct {
    int32_t status;
    char message[256];
} ErrorEvent;

static void call_js_session_error(napi_env env, napi_value cb, void * ctx, void * data) {
    (void)ctx;
    ErrorEvent * ev = (ErrorEvent *)data;
    if (env && cb) {
        napi_value undef, args[2];
        if (napi_get_undefined(env, &undef) == napi_ok &&
            napi_create_int32(env, ev->status, &args[0]) == napi_ok &&
            napi_create_string_utf8(env, ev->message, NAPI_AUTO_LENGTH, &args[1]) == napi_ok) {
            napi_call_function(env, undef, cb, 2, args, NULL);
        }
    }
    free(ev);
}

static void c_on_session_error(avf_status_t status, const char * message, void * ud) {
    NodeSessionWrap * w = (NodeSessionWrap *)ud;
    if (!w || !w->tsfn_error) return;
    ErrorEvent * ev = (ErrorEvent *)malloc(sizeof(*ev));
    if (!ev) return;
    ev->status = status;
    snprintf(ev->message, sizeof(ev->message), "%s", message ? message : "");
    if (napi_call_threadsafe_function(w->tsfn_error, ev, napi_tsfn_nonblocking) != napi_ok) free(ev);
}

typedef struct {
    bool is_speaking;
} SpeechEvent;

typedef struct {
    float prob;
    bool is_speaking;
} VadEvent;

typedef struct {
    char * text;
    char language[16];
    napi_deferred drained;
    napi_threadsafe_function drain_queue;
} UtteranceEvent;

typedef struct {
    char * confirmed;
    char * partial;
    bool is_final;
} PartialEvent;

static void call_js_speech(napi_env env, napi_value js_cb, void * ctx, void * data) {
    (void)ctx;
    SpeechEvent * ev = (SpeechEvent *)data;
    if (env && js_cb) {
        napi_value undef = NULL, arg = NULL;
        napi_get_undefined(env, &undef);
        napi_get_boolean(env, ev->is_speaking, &arg);
        napi_call_function(env, undef, js_cb, 1, &arg, NULL);
    }
    free(ev);
}

static void call_js_vad(napi_env env, napi_value js_cb, void * ctx, void * data) {
    (void)ctx;
    VadEvent * ev = (VadEvent *)data;
    if (env && js_cb) {
        napi_value undef = NULL, obj = NULL;
        napi_get_undefined(env, &undef);
        napi_create_object(env, &obj);
        set_prop_f64(env, obj, "prob", ev->prob);
        set_prop_bool(env, obj, "isSpeaking", ev->is_speaking);
        napi_call_function(env, undef, js_cb, 1, &obj, NULL);
    }
    free(ev);
}

static void call_js_utterance(napi_env env, napi_value js_cb, void * ctx, void * data) {
    UtteranceQueueState *state = ctx;
    UtteranceEvent * ev = (UtteranceEvent *)data;
    if (ev->drained) {
        if (env) {
            napi_value undef;
            const long dropped = counter_clear(&state->dropped);
            if (dropped != 0) {
                char detail[112];
                snprintf(detail, sizeof(detail), "Session lost %ld final transcript event(s) under backpressure", dropped);
                napi_value message, error, code;
                napi_create_string_utf8(env, detail, NAPI_AUTO_LENGTH, &message);
                napi_create_string_utf8(env, "AVF_SESSION_OVERLOAD", NAPI_AUTO_LENGTH, &code);
                napi_create_error(env, code, message, &error);
                napi_reject_deferred(env, ev->drained, error);
            } else {
                napi_get_undefined(env, &undef);
                napi_resolve_deferred(env, ev->drained, undef);
            }
            napi_unref_threadsafe_function(env, ev->drain_queue);
        }
        free(ev);
        return;
    }
    counter_add(&state->pending, -1);
    if (env && js_cb) {
        napi_value undef = NULL, obj = NULL;
        napi_get_undefined(env, &undef);
        napi_create_object(env, &obj);
        set_prop_str(env, obj, "text", ev->text ? ev->text : "");
        set_prop_str(env, obj, "language", ev->language);
        napi_call_function(env, undef, js_cb, 1, &obj, NULL);
    }
    free(ev->text);
    free(ev);
}

static void call_js_partial(napi_env env, napi_value js_cb, void * ctx, void * data) {
    (void)ctx;
    PartialEvent * ev = (PartialEvent *)data;
    if (env && js_cb) {
        napi_value undef = NULL, obj = NULL;
        napi_get_undefined(env, &undef);
        napi_create_object(env, &obj);
        set_prop_str(env, obj, "confirmed", ev->confirmed ? ev->confirmed : "");
        set_prop_str(env, obj, "partial", ev->partial ? ev->partial : "");
        set_prop_bool(env, obj, "isFinal", ev->is_final);
        napi_call_function(env, undef, js_cb, 1, &obj, NULL);
    }
    free(ev->confirmed);
    free(ev->partial);
    free(ev);
}

static void c_on_speech_state(bool speaking, void * ud) {
    NodeSessionWrap * w = (NodeSessionWrap *)ud;
    if (!w || !w->tsfn_speech) return;
    SpeechEvent * ev = (SpeechEvent *)malloc(sizeof(SpeechEvent));
    if (!ev) return;
    ev->is_speaking = speaking;
    if (napi_call_threadsafe_function(w->tsfn_speech, ev, napi_tsfn_nonblocking) != napi_ok) {
        free(ev);
    }
}

static void c_on_vad_prob(float prob, bool is_speaking, void * ud) {
    NodeSessionWrap * w = (NodeSessionWrap *)ud;
    if (!w || !w->tsfn_vad) return;
    VadEvent * ev = (VadEvent *)malloc(sizeof(VadEvent));
    if (!ev) return;
    ev->prob = prob;
    ev->is_speaking = is_speaking;
    if (napi_call_threadsafe_function(w->tsfn_vad, ev, napi_tsfn_nonblocking) != napi_ok) {
        free(ev);
    }
}

static void c_on_utterance(const avf_stt_result_t * res, const float * pcm, size_t n, void * ud) {
    (void)pcm; (void)n;
    NodeSessionWrap * w = (NodeSessionWrap *)ud;
    if (!w || !w->tsfn_utterance || !res) return;
    UtteranceQueueState *state = w->utterance_state;
    if (counter_add(&state->pending, 1) >= UTTERANCE_LIMIT) {
        counter_add(&state->pending, -1);
        counter_add(&state->dropped, 1);
        return;
    }
    UtteranceEvent *ev = calloc(1, sizeof(*ev));
    if (ev) {
        if (res->text) {
            const size_t len = strlen(res->text);
            ev->text = malloc(len + 1);
            if (ev->text) memcpy(ev->text, res->text, len + 1);
        }
        if (!res->text || ev->text) {
            snprintf(ev->language, sizeof(ev->language), "%s", res->language);
            if (napi_call_threadsafe_function(w->tsfn_utterance, ev, napi_tsfn_nonblocking) == napi_ok) return;
        }
        free(ev->text);
        free(ev);
    }
    counter_add(&state->pending, -1);
    counter_add(&state->dropped, 1);
}

static void c_on_partial(const char * confirmed, const char * partial, bool is_final, void * ud) {
    NodeSessionWrap * w = (NodeSessionWrap *)ud;
    if (!w || !w->tsfn_partial) return;
    PartialEvent * ev = (PartialEvent *)calloc(1, sizeof(PartialEvent));
    if (!ev) return;
    if (confirmed) {
        size_t len = strlen(confirmed);
        ev->confirmed = (char *)malloc(len + 1);
        if (!ev->confirmed) { free(ev); return; }
        memcpy(ev->confirmed, confirmed, len + 1);
    }
    if (partial) {
        size_t len = strlen(partial);
        ev->partial = (char *)malloc(len + 1);
        if (!ev->partial) { free(ev->confirmed); free(ev); return; }
        memcpy(ev->partial, partial, len + 1);
    }
    ev->is_final = is_final;
    if (napi_call_threadsafe_function(w->tsfn_partial, ev, napi_tsfn_nonblocking) != napi_ok) {
        free(ev->confirmed);
        free(ev->partial);
        free(ev);
    }
}

static void release_session_resources(NodeSessionWrap * w, napi_threadsafe_function_release_mode mode) {
    if (!w) return;
    napi_threadsafe_function * callbacks[] = {
        &w->tsfn_speech, &w->tsfn_utterance, &w->tsfn_partial, &w->tsfn_vad, &w->tsfn_error,
    };
    for (size_t i = 0; i < sizeof(callbacks) / sizeof(callbacks[0]); ++i) {
        if (*callbacks[i]) {
            const napi_threadsafe_function_release_mode callback_mode = callbacks[i] == &w->tsfn_utterance
                ? napi_tsfn_release : mode;
            napi_release_threadsafe_function(*callbacks[i], callback_mode);
            *callbacks[i] = NULL;
        }
    }
}

static void free_session_wrap(NodeSessionWrap * w) {
    if (!w) return;
    (void)avf_session_destroy(&w->handle);
    // Workers can still reference this wrapper if shutdown could not join them.
    if (w->handle) return;
    release_session_resources(w, napi_tsfn_release);
    free(w);
}

static void fin_session(napi_env env, void * data, void * hint) {
    (void)env; (void)hint;
    free_session_wrap((NodeSessionWrap *)data);
}

static napi_value js_session_create(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);

    NodeSessionWrap * w = (NodeSessionWrap *)calloc(1, sizeof(NodeSessionWrap));
    if (!w) {
        napi_throw_error(env, NULL, "Could not allocate session handle");
        return NULL;
    }
    avf_session_config_t cfg = avf_session_config_default();

    char * tts_voice = NULL, * tts_language = NULL;
    char * stt_p = NULL, * tts_p = NULL, * vad_p = NULL, * den_p = NULL, * lang = NULL, * prompt = NULL;
    if (argc >= 1) {
        stt_p = opt_str(env, argv[0], "sttModelPath");
        tts_p = opt_str(env, argv[0], "ttsModelPath");
        vad_p = opt_str(env, argv[0], "vadModelPath");
        den_p = opt_str(env, argv[0], "denoiserModelPath");
        lang = opt_str(env, argv[0], "language");
        cfg.stt.model_path = stt_p;
        if (lang) cfg.stt.language = lang;
        cfg.stt.backend = (avf_backend_mode_t)opt_i32(env, argv[0], "sttBackend", (int32_t)cfg.stt.backend);
        cfg.stt.device_index = opt_i32(env, argv[0], "sttDeviceIndex", cfg.stt.device_index);
        cfg.stt.threads = opt_i32(env, argv[0], "sttThreads", cfg.stt.threads);
        cfg.stt.temperature = (float)opt_f64(env, argv[0], "sttTemperature", cfg.stt.temperature);
        parse_stt_sub_options(env, argv[0], &cfg.stt, &prompt);

        cfg.tts.model_path = tts_p;
        cfg.tts.backend = (avf_backend_mode_t)opt_i32(env, argv[0], "ttsBackend", (int32_t)cfg.tts.backend);
        cfg.tts.device_index = opt_i32(env, argv[0], "ttsDeviceIndex", cfg.tts.device_index);
        if (lang && strcmp(lang, "auto") != 0) cfg.tts.language = lang;

        napi_value tts_options;
        if (get_opt_prop(env, argv[0], "ttsOptions", &tts_options)) {
            parse_tts_config_options(env, tts_options, &cfg.tts);
            tts_voice = opt_str(env, tts_options, "voice");
            tts_language = opt_str(env, tts_options, "language");
            if (tts_voice) cfg.tts.voice = tts_voice;
            if (tts_language) cfg.tts.language = tts_language;
        }
        cfg.audio_stream.capture_device_index = opt_i32(env, argv[0], "captureDeviceIndex", cfg.audio_stream.capture_device_index);
        cfg.audio_stream.playback_device_index = opt_i32(env, argv[0], "playbackDeviceIndex", cfg.audio_stream.playback_device_index);
        cfg.vad.model_path = vad_p;
        cfg.vad.threshold = (float)opt_f64(env, argv[0], "vadThreshold", cfg.vad.threshold);
        cfg.denoiser.model_path = den_p;

        cfg.enable_stt = opt_bool(env, argv[0], "enableStt", stt_p != NULL);
        cfg.enable_tts = opt_bool(env, argv[0], "enableTts", tts_p != NULL);
        cfg.enable_vad = opt_bool(env, argv[0], "enableVad", vad_p != NULL);
        cfg.enable_denoiser = opt_bool(env, argv[0], "enableDenoiser", den_p != NULL);
        cfg.audio_proc.enable_high_pass_filter = opt_bool(env, argv[0], "highPassFilter", cfg.audio_proc.enable_high_pass_filter);
        cfg.audio_proc.enable_aec3 = opt_bool(env, argv[0], "aec3", cfg.audio_proc.enable_aec3);
        cfg.audio_proc.enable_agc2 = opt_bool(env, argv[0], "agc2", cfg.audio_proc.enable_agc2);
        cfg.enable_audio_proc = cfg.audio_proc.enable_high_pass_filter || cfg.audio_proc.enable_aec3 || cfg.audio_proc.enable_agc2;
        cfg.enable_audio_io = opt_bool(env, argv[0], "audioIo", cfg.enable_audio_io);
        cfg.enable_barge_in = opt_bool(env, argv[0], "bargeIn", cfg.enable_barge_in);
        cfg.barge_in_strategy = (avf_barge_in_strategy_t)opt_i32(
            env, argv[0], "bargeInStrategy", (int32_t)cfg.barge_in_strategy);
        cfg.barge_in_min_speech_ms = opt_i32(env, argv[0], "bargeInMinSpeechMs", cfg.barge_in_min_speech_ms);
        cfg.barge_in_vad_threshold = (float)opt_f64(env, argv[0], "bargeInVadThreshold", cfg.barge_in_vad_threshold);
        cfg.stt_stream_mode = (avf_stt_stream_mode_t)opt_i32(env, argv[0], "sttStreamMode", (int32_t)cfg.stt_stream_mode);
        cfg.stt_stream.step_ms = opt_i32(env, argv[0], "stepMs", cfg.stt_stream.step_ms);
        cfg.stt_stream.max_window_ms = opt_i32(env, argv[0], "maxWindowMs", cfg.stt_stream.max_window_ms);
        cfg.stt_stream.timestamp_tail_frames = opt_i32(env, argv[0], "timestampTailFrames", cfg.stt_stream.timestamp_tail_frames);
        cfg.stt_stream.adaptive_final_refinement = opt_bool(env, argv[0], "adaptiveFinalRefinement", false);
        cfg.denoise_mode = (avf_denoise_mode_t)opt_i32(env, argv[0], "denoiseMode", (int32_t)cfg.denoise_mode);
        cfg.end_silence_ms = opt_i32(env, argv[0], "endSilenceMs", cfg.end_silence_ms);
        cfg.pre_roll_ms = opt_i32(env, argv[0], "preRollMs", cfg.pre_roll_ms);
        cfg.max_utterance_ms = opt_i32(env, argv[0], "maxUtteranceMs", cfg.max_utterance_ms);

        bool callbacks_ok = true;
        napi_value cb_sp = NULL, cb_ut = NULL, cb_pt = NULL, cb_vd = NULL;
        if (get_opt_prop(env, argv[0], "onSpeechState", &cb_sp)) {
            napi_value name = NULL;
            callbacks_ok = callbacks_ok &&
                napi_create_string_utf8(env, "avf_speech", NAPI_AUTO_LENGTH, &name) == napi_ok &&
                napi_create_threadsafe_function(env, cb_sp, NULL, name, 32, 1, NULL, NULL, NULL,
                                                call_js_speech, &w->tsfn_speech) == napi_ok;
            if (w->tsfn_speech) napi_unref_threadsafe_function(env, w->tsfn_speech);
            cfg.on_speech_state = c_on_speech_state;
        }
        if (callbacks_ok && get_opt_prop(env, argv[0], "onUtterance", &cb_ut)) {
            napi_value name = NULL;
            w->utterance_state = calloc(1, sizeof(*w->utterance_state));
#if !defined(_MSC_VER) || defined(__clang__)
            if (w->utterance_state) {
                atomic_init(&w->utterance_state->pending, 0);
                atomic_init(&w->utterance_state->dropped, 0);
            }
#endif
            callbacks_ok = w->utterance_state &&
                napi_create_string_utf8(env, "avf_utterance", NAPI_AUTO_LENGTH, &name) == napi_ok &&
                napi_create_threadsafe_function(env, cb_ut, NULL, name, UTTERANCE_QUEUE_CAPACITY, 1,
                    w->utterance_state, free_utterance_state, w->utterance_state,
                    call_js_utterance, &w->tsfn_utterance) == napi_ok;
            if (callbacks_ok) {
                napi_unref_threadsafe_function(env, w->tsfn_utterance);
            } else {
                free(w->utterance_state);
                w->utterance_state = NULL;
            }
            cfg.on_utterance = c_on_utterance;
        }
        if (callbacks_ok && get_opt_prop(env, argv[0], "onPartial", &cb_pt)) {
            napi_value name = NULL;
            callbacks_ok = callbacks_ok &&
                napi_create_string_utf8(env, "avf_partial", NAPI_AUTO_LENGTH, &name) == napi_ok &&
                napi_create_threadsafe_function(env, cb_pt, NULL, name, 32, 1, NULL, NULL, NULL,
                                                call_js_partial, &w->tsfn_partial) == napi_ok;
            if (w->tsfn_partial) napi_unref_threadsafe_function(env, w->tsfn_partial);
            cfg.on_partial_transcript = c_on_partial;
        }
        if (callbacks_ok && get_opt_prop(env, argv[0], "onVadProb", &cb_vd)) {
            napi_value name = NULL;
            callbacks_ok = callbacks_ok &&
                napi_create_string_utf8(env, "avf_vad", NAPI_AUTO_LENGTH, &name) == napi_ok &&
                napi_create_threadsafe_function(env, cb_vd, NULL, name, 16, 1, NULL, NULL, NULL,
                                                call_js_vad, &w->tsfn_vad) == napi_ok;
            if (w->tsfn_vad) napi_unref_threadsafe_function(env, w->tsfn_vad);
            cfg.on_vad_prob = c_on_vad_prob;
        }
        if (!callbacks_ok) {
            free(tts_voice); free(tts_language);
    free(stt_p); free(tts_p); free(vad_p); free(den_p); free(lang); free(prompt);
            free_session_wrap(w);
            napi_throw_type_error(env, NULL, "Could not register session callback");
            return NULL;
        }
    }
    cfg.user_data = w;
    bool error_callback_ok = true;
    napi_value error_cb = NULL;
    if (argc > 0 && get_opt_prop(env, argv[0], "onError", &error_cb)) {
        napi_value name = NULL;
        error_callback_ok =
            napi_create_string_utf8(env, "avf_error", NAPI_AUTO_LENGTH, &name) == napi_ok &&
            napi_create_threadsafe_function(env, error_cb, NULL, name, 16, 1, NULL, NULL, NULL,
                                           call_js_session_error, &w->tsfn_error) == napi_ok;
        if (error_callback_ok) {
            napi_unref_threadsafe_function(env, w->tsfn_error);
            cfg.on_error = c_on_session_error;
        }
    }
    avf_status_t st = error_callback_ok ? avf_session_create(&cfg, &w->handle) : AVF_ERR_INVALID_ARG;
    free(tts_voice); free(tts_language);
    free(stt_p); free(tts_p); free(vad_p); free(den_p); free(lang); free(prompt);
    if (!error_callback_ok) {
        free_session_wrap(w);
        napi_throw_type_error(env, NULL, "Could not register session onError callback");
        return NULL;
    }
    if (!check_avf(env, st)) { free_session_wrap(w); return NULL; }

    napi_value ext = NULL;
    napi_create_external(env, w, fin_session, NULL, &ext);
    return ext;
}

static napi_value js_session_start(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    NodeSessionWrap * w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (w && w->stop_pending) {
        napi_throw_error(env, NULL, "Wait for session stop to complete before restarting");
    } else if (w) check_avf(env, avf_session_start(w->handle));
    return NULL;
}

typedef struct {
    NodeSessionWrap * wrap;
    napi_async_work work;
    napi_ref external;
    napi_deferred promise;
    avf_status_t status;
    char message[256];
    char *text;
} SessionWork;

static void execute_session_work(napi_env env, void *data) {
    (void)env;
    SessionWork *stop = data;
    stop->status = stop->text
        ? avf_session_speak_text(stop->wrap->handle, stop->text)
        : avf_session_stop(stop->wrap->handle);
    if (stop->status != AVF_OK) {
        const char *message = avf_last_error();
        snprintf(stop->message, sizeof(stop->message), "%s",
                 message && message[0] ? message : avf_status_string(stop->status));
    }
}

static bool queue_session_drain(napi_env env, napi_threadsafe_function queue, napi_deferred deferred) {
    UtteranceEvent *marker = calloc(1, sizeof(*marker));
    if (!marker) return false;
    marker->drained = deferred;
    marker->drain_queue = queue;
    if (napi_ref_threadsafe_function(env, queue) != napi_ok) {
        free(marker);
        return false;
    }
    if (napi_call_threadsafe_function(queue, marker, napi_tsfn_nonblocking) != napi_ok) {
        napi_unref_threadsafe_function(env, queue);
        free(marker);
        return false;
    }
    return true;
}

static void complete_session_work(napi_env env, napi_status status, void *data) {
    SessionWork *stop = data;
    NodeSessionWrap *w = stop->wrap;
    const char *message = NULL;
    if (status != napi_ok) {
        message = status == napi_cancelled && stop->text
            ? "Session speech cancelled" : "Could not complete asynchronous session operation";
    } else if (stop->status != AVF_OK) {
        message = stop->message;
    } else if (!stop->text && w->tsfn_utterance) {
        if (!queue_session_drain(env, w->tsfn_utterance, stop->promise)) {
            message = "Could not drain session utterance callbacks";
        }
    } else {
        napi_value undef;
        napi_get_undefined(env, &undef);
        napi_resolve_deferred(env, stop->promise, undef);
    }
    if (message) {
        napi_value error_text, error, code = NULL;
        if (stop->status != AVF_OK) {
            char code_text[16];
            snprintf(code_text, sizeof(code_text), "AVF_%d", (int)stop->status);
            napi_create_string_utf8(env, code_text, NAPI_AUTO_LENGTH, &code);
        }
        napi_create_string_utf8(env, message, NAPI_AUTO_LENGTH, &error_text);
        napi_create_error(env, code, error_text, &error);
        napi_reject_deferred(env, stop->promise, error);
    }
    if (stop->text) w->speech_work = NULL;
    else w->stop_pending = false;
    free(stop->text);
    napi_delete_reference(env, stop->external);
    napi_delete_async_work(env, stop->work);
    free(stop);
}

static napi_value queue_session_work(napi_env env, napi_callback_info info, bool speak) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    if (argc < (speak ? 2u : 1u)) {
        napi_throw_type_error(env, NULL, "Missing session operation arguments");
        return NULL;
    }
    NodeSessionWrap *w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (!w) return NULL;
    if (w->stop_pending || (speak && w->speech_work)) {
        napi_throw_error(env, NULL, "Session operation is already pending");
        return NULL;
    }
    char *text = speak ? dup_js_str(env, argv[1]) : NULL;
    if (speak && (!text || !text[0])) {
        free(text);
        napi_throw_type_error(env, NULL, "Expected non-empty synthesis text");
        return NULL;
    }
    SessionWork *stop = calloc(1, sizeof(*stop));
    napi_value promise, name;
    const char *label = speak ? "assistvoxflow:sessionSpeak" : "assistvoxflow:sessionStop";
    if (!stop ||
        napi_create_string_utf8(env, label, NAPI_AUTO_LENGTH, &name) != napi_ok ||
        napi_create_reference(env, argv[0], 1, &stop->external) != napi_ok ||
        napi_create_async_work(env, NULL, name, execute_session_work, complete_session_work, stop, &stop->work) != napi_ok ||
        napi_create_promise(env, &stop->promise, &promise) != napi_ok) {
        if (stop && stop->work) napi_delete_async_work(env, stop->work);
        if (stop && stop->external) napi_delete_reference(env, stop->external);
        free(text);
        free(stop);
        napi_throw_error(env, NULL, "Could not prepare asynchronous session operation");
        return NULL;
    }
    stop->wrap = w;
    stop->text = text;
    if (speak) {
        w->speech_work = stop->work;
    } else {
        w->stop_pending = true;
        if (w->speech_work) napi_cancel_async_work(env, w->speech_work);
    }
    if (napi_queue_async_work(env, stop->work) != napi_ok) complete_session_work(env, napi_generic_failure, stop);
    return promise;
}

static napi_value js_session_stop(napi_env env, napi_callback_info info) {
    return queue_session_work(env, info, false);
}

static napi_value js_session_speak_async(napi_env env, napi_callback_info info) {
    return queue_session_work(env, info, true);
}

static napi_value js_session_push_pcm(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    NodeSessionWrap * w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (!w) return NULL;
    if (w->stop_pending) {
        napi_throw_error(env, NULL, "Session stop is pending");
        return NULL;
    }
    const float * ptr = NULL; size_t n = 0;
    if (!get_float32_view(env, argv[1], &ptr, &n)) return NULL;
    check_avf(env, avf_session_push_capture_pcm(w->handle, ptr, n));
    return NULL;
}

static napi_value js_session_speak(napi_env env, napi_callback_info info) {
    size_t argc = 2; napi_value argv[2];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    NodeSessionWrap * w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (!w) return NULL;
    if (w->stop_pending || w->speech_work) {
        napi_throw_error(env, NULL, "Session stop is pending");
        return NULL;
    }
    char * text = dup_js_str(env, argv[1]);
    avf_status_t st = avf_session_speak_text(w->handle, text);
    free(text);
    check_avf(env, st);
    return NULL;
}

static napi_value js_session_interrupt(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    NodeSessionWrap * w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (w && w->handle) {
        if (w->speech_work) napi_cancel_async_work(env, w->speech_work);
        avf_session_interrupt(w->handle);
    }
    return NULL;
}

static napi_value js_session_audio_telemetry(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1], snapshot;
    napi_get_cb_info(env, info, &argc, argv, NULL, NULL);
    NodeSessionWrap *w = (NodeSessionWrap *)unwrap_ptr(env, argv[0]);
    if (!w) return NULL;
    avf_audio_stream_telemetry_t counts;
    if (!avf_session_get_audio_telemetry(w->handle, &counts)) {
        napi_get_null(env, &snapshot);
        return snapshot;
    }
    napi_create_object(env, &snapshot);
    set_prop_f64(env, snapshot, "captureInputFrames", (double)counts.capture_input_frames);
    set_prop_f64(env, snapshot, "captureInputFramesDropped", (double)counts.capture_input_frames_dropped);
    set_prop_f64(env, snapshot, "captureOutputFrames", (double)counts.capture_output_frames);
    set_prop_f64(env, snapshot, "captureRingFramesDropped", (double)counts.capture_ring_frames_dropped);
    set_prop_f64(env, snapshot, "captureResamplerErrors", (double)counts.capture_resampler_errors);
    set_prop_f64(env, snapshot, "renderFramesDropped", (double)counts.render_frames_dropped);
    set_prop_f64(env, snapshot, "playbackFramesWritten", (double)counts.playback_frames_written);
    set_prop_f64(env, snapshot, "playbackFramesRendered", (double)counts.playback_frames_rendered);
    set_prop_f64(env, snapshot, "playbackUnderrunFrames", (double)counts.playback_underrun_frames);
    set_prop_f64(env, snapshot, "captureInputRate", (double)counts.capture_input_rate);
    set_prop_f64(env, snapshot, "captureOutputRate", (double)counts.capture_output_rate);
    set_prop_f64(env, snapshot, "playbackRate", (double)counts.playback_rate);
    set_prop_f64(env, snapshot, "playbackFramesDiscarded", (double)avf_session_playback_frames_discarded(w->handle));
    return snapshot;
}

static napi_value js_session_close(napi_env env, napi_callback_info info) {
    size_t argc = 1; napi_value argv[1];
    if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok || argc < 1) return NULL;
    void * data = NULL;
    if (napi_get_value_external(env, argv[0], &data) == napi_ok && data) {
        NodeSessionWrap *w = data;
        if (w->stop_pending || w->speech_work) {
            napi_throw_error(env, NULL, "Wait for session work to complete before closing");
            return NULL;
        }
        const avf_status_t status = avf_session_destroy(&w->handle);
        if (!w->handle) release_session_resources(w, napi_tsfn_abort);
        if (status != AVF_OK) {
            throw_avf_error(env, status);
            napi_value error, closed;
            if (napi_get_and_clear_last_exception(env, &error) == napi_ok) {
                if (napi_get_boolean(env, w->handle == NULL, &closed) == napi_ok) {
                    napi_set_named_property(env, error, "sessionClosed", closed);
                }
                napi_throw(env, error);
            }
            return NULL;
        }
    }
    return NULL;
}

/* -------------------------------------------------------------------------- */
/* Module Registration                                                        */
/* -------------------------------------------------------------------------- */

static napi_value Init(napi_env env, napi_value exports) {
    if (avf_abi_version() != AVF_ABI_VERSION) {
        napi_throw_error(env, NULL, "AssistVoxFlow native ABI does not match compiled addon");
        return NULL;
    }
    // Earlier addons forwarded only the runtime probe, even when compiled against older headers.
    set_prop_i32(env, exports, "compiledAbiVersion", AVF_ABI_VERSION);
    const napi_property_descriptor props[] = {
        { "abiVersion", NULL, js_abi_version, NULL, NULL, NULL, napi_default, NULL },
        { "capabilities", NULL, js_capabilities, NULL, NULL, NULL, napi_default, NULL },
        { "hardwareProfile", NULL, js_hardware_profile, NULL, NULL, NULL, napi_default, NULL },
        { "recommendModel", NULL, js_recommend_model, NULL, NULL, NULL, napi_default, NULL },
        { "listDevices", NULL, js_list_devices, NULL, NULL, NULL, napi_default, NULL },
        { "listAudioDevices", NULL, js_list_audio_devices, NULL, NULL, NULL, napi_default, NULL },
        { "loadAudio", NULL, js_load_audio, NULL, NULL, NULL, napi_default, NULL },
        { "saveWav", NULL, js_save_wav, NULL, NULL, NULL, napi_default, NULL },
        { "resamplerCreate", NULL, js_resampler_create, NULL, NULL, NULL, napi_default, NULL },
        { "resamplerProcess", NULL, js_resampler_process, NULL, NULL, NULL, napi_default, NULL },
        { "resamplerFlush", NULL, js_resampler_flush, NULL, NULL, NULL, napi_default, NULL },
        { "resamplerFree", NULL, js_resampler_free, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcCreate", NULL, js_audio_proc_create, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcAnalyzeRender", NULL, js_audio_proc_analyze_render, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcProcessCapture", NULL, js_audio_proc_process_capture, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcFree", NULL, js_audio_proc_free, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserCreate", NULL, js_denoiser_create, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserProcessPcm", NULL, js_denoiser_process_pcm, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserFlushPcm", NULL, js_denoiser_flush_pcm, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserDenoiseOffline", NULL, js_denoiser_denoise_offline, NULL, NULL, NULL, napi_default, NULL },
        { "resamplerReset", NULL, js_resampler_reset, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcReset", NULL, js_audio_proc_reset, NULL, NULL, NULL, napi_default, NULL },
        { "audioProcSetStreamDelayMs", NULL, js_audio_proc_set_delay, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserReset", NULL, js_denoiser_reset, NULL, NULL, NULL, napi_default, NULL },
        { "vadReset", NULL, js_vad_reset, NULL, NULL, NULL, napi_default, NULL },
        { "denoiserFree", NULL, js_denoiser_free, NULL, NULL, NULL, napi_default, NULL },
        { "vadCreate", NULL, js_vad_create, NULL, NULL, NULL, napi_default, NULL },
        { "vadDetect", NULL, js_vad_detect, NULL, NULL, NULL, napi_default, NULL },
        { "vadFree", NULL, js_vad_free, NULL, NULL, NULL, napi_default, NULL },
        { "sttCreate", NULL, js_stt_create, NULL, NULL, NULL, napi_default, NULL },
        { "sttActiveBackend", NULL, js_stt_active_backend, NULL, NULL, NULL, napi_default, NULL },
        { "sttEngineName", NULL, js_stt_engine_name, NULL, NULL, NULL, napi_default, NULL },
        { "sttSetOptions", NULL, js_stt_set_options, NULL, NULL, NULL, napi_default, NULL },
        { "sttTranscribePcm", NULL, js_stt_transcribe_pcm, NULL, NULL, NULL, napi_default, NULL },
        { "sttTranscribeFile", NULL, js_stt_transcribe_file, NULL, NULL, NULL, napi_default, NULL },
        { "sttFree", NULL, js_stt_free, NULL, NULL, NULL, napi_default, NULL },
        { "sttStreamCreate", NULL, js_stt_stream_create, NULL, NULL, NULL, napi_default, NULL },
        { "sttStreamPush", NULL, js_stt_stream_push, NULL, NULL, NULL, napi_default, NULL },
        { "sttStreamFlush", NULL, js_stt_stream_flush, NULL, NULL, NULL, napi_default, NULL },
        { "sttStreamReset", NULL, js_stt_stream_reset, NULL, NULL, NULL, napi_default, NULL },
        { "sttStreamFree", NULL, js_stt_stream_free, NULL, NULL, NULL, napi_default, NULL },
        { "ttsCreate", NULL, js_tts_create, NULL, NULL, NULL, napi_default, NULL },
        { "ttsActiveBackend", NULL, js_tts_active_backend, NULL, NULL, NULL, napi_default, NULL },
        { "ttsSetOptions", NULL, js_tts_set_options, NULL, NULL, NULL, napi_default, NULL },
        { "ttsSynthesize", NULL, js_tts_synthesize, NULL, NULL, NULL, napi_default, NULL },
        { "ttsSynthesizeStream", NULL, js_tts_synthesize_stream, NULL, NULL, NULL, napi_default, NULL },
        { "ttsCancel", NULL, js_tts_cancel, NULL, NULL, NULL, napi_default, NULL },
        { "ttsFree", NULL, js_tts_free, NULL, NULL, NULL, napi_default, NULL },
        { "sessionCreate", NULL, js_session_create, NULL, NULL, NULL, napi_default, NULL },
        { "sessionStart", NULL, js_session_start, NULL, NULL, NULL, napi_default, NULL },
        { "sessionStop", NULL, js_session_stop, NULL, NULL, NULL, napi_default, NULL },
        { "sessionPushPcm", NULL, js_session_push_pcm, NULL, NULL, NULL, napi_default, NULL },
        { "sessionSpeakAsync", NULL, js_session_speak_async, NULL, NULL, NULL, napi_default, NULL },
        { "sessionSpeak", NULL, js_session_speak, NULL, NULL, NULL, napi_default, NULL },
        { "sessionInterrupt", NULL, js_session_interrupt, NULL, NULL, NULL, napi_default, NULL },
        { "sessionAudioTelemetry", NULL, js_session_audio_telemetry, NULL, NULL, NULL, napi_default, NULL },
        { "sessionClose", NULL, js_session_close, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
