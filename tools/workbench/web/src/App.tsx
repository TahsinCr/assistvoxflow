import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  HardDrive,
  Mic,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Power,
  Radio,
  Sliders,
  Square,
  Trash2,
  Upload,
  Volume2,
  Zap,
} from 'lucide-react';
import {
  BrowserMicStream,
  LivePcmPlayer,
  encodeWav16k,
  listBrowserMicrophones,
} from './audioUtils';
import { AudioSpectrum } from './AudioSpectrum';
import type { CatalogModel, ModelKind, SystemUsage, TabId, WorkbenchInfo } from './types';

function fmtMb(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || Number.isNaN(mb)) return '—';
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${Math.round(mb)} MB`;
}

function fmtUptime(s: number | null | undefined): string {
  if (s === null || s === undefined) return '—';
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

function UsageBar({ pct, tone }: { pct: number | null | undefined; tone?: 'ok' | 'warn' | 'err' | 'accent' }) {
  const v = Math.max(0, Math.min(100, pct ?? 0));
  const auto = v >= 90 ? 'err' : v >= 70 ? 'warn' : 'accent';
  return (
    <div className="usage-bar">
      <div className={`usage-fill ${tone ?? auto}`} style={{ width: `${v}%` }} />
    </div>
  );
}

function b64ToAudioUrl(b64: string): string {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
}

interface LogEntry {
  ts: string;
  level: 'info' | 'ok' | 'warn' | 'err';
  msg: string;
}

export default function App() {
  const [info, setInfo] = useState<WorkbenchInfo | null>(null);
  const [tab, setTab] = useState<TabId>('stt');
  const [logCollapsed, setLogCollapsed] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorWidth, setInspectorWidth] = useState(370);
  const [logHeight, setLogHeight] = useState(175);
  const [logs, setLogs] = useState<LogEntry[]>([]);

  // Shared hardware & language
  const [backend, setBackend] = useState('auto');
  const [deviceIndex, setDeviceIndex] = useState(-1);
  const [threads, setThreads] = useState(0);
  const [language, setLanguage] = useState('auto');

  // Browser mic selection
  const [browserMics, setBrowserMics] = useState<Array<{ deviceId: string; label: string }>>([]);
  const [selectedMicId, setSelectedMicId] = useState('');
  const [nativeCapIdx, setNativeCapIdx] = useState(-1);
  const [nativePlayIdx, setNativePlayIdx] = useState(-1);

  // STT params
  const [sttModel, setSttModel] = useState('auto');
  const [beamSize, setBeamSize] = useState(5);
  const [temperature, setTemperature] = useState(0.0);
  const [initialPrompt, setInitialPrompt] = useState('');
  const [flashAttn, setFlashAttn] = useState(true);
  const [translate, setTranslate] = useState(false);
  const [noTimestamps, setNoTimestamps] = useState(false);
  const [suppressBlank, setSuppressBlank] = useState(true);
  const [sttUseVad, setSttUseVad] = useState(false);
  const [sttDenoise, setSttDenoise] = useState(false);
  const [sttStreamMode, setSttStreamMode] = useState('auto');
  const [stepMs, setStepMs] = useState(0);
  const [maxWindowMs, setMaxWindowMs] = useState(15000);
  const [alignAttTail, setAlignAttTail] = useState(0);
  // Qwen3-ASR params
  const [qwenContext, setQwenContext] = useState('');
  const [qwenMaxTokens, setQwenMaxTokens] = useState(256);
  const [qwenTopP, setQwenTopP] = useState(0.95);
  const [qwenCtxSize, setQwenCtxSize] = useState(4096);
  // Balbal ONNX params
  const [balbalItn, setBalbalItn] = useState(true);
  const [balbalTemp, setBalbalTemp] = useState(1.0);
  const [balbalBlankBias, setBalbalBlankBias] = useState(0.0);
  const isQwenStt = sttModel.toLowerCase().includes('qwen3-asr');
  const isBalbalStt = sttModel.toLowerCase().includes('balbal');

  // STT state
  const [sttMode, setSttMode] = useState<'normal' | 'live_mic' | 'live_file'>('normal');
  const [sttRecording, setSttRecording] = useState(false);
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [sttBusy, setSttBusy] = useState(false);
  const [sttRes, setSttRes] = useState<any>(null);
  const [sttLivePartial, setSttLivePartial] = useState('');
  const [sttLiveFinal, setSttLiveFinal] = useState<string[]>([]);
  const [sttStreamStats, setSttStreamStats] = useState<{ step: number; stepMs: number; mode: string } | null>(null);

  // TTS params & state
  const [ttsModel, setTtsModel] = useState('auto');
  const [ttsText, setTtsText] = useState(
    'Merhaba, ben AssistVoxFlow. Gerçek zamanlı, çevrimdışı sesli asistan altyapısıyım.',
  );
  const [ttsLang, setTtsLang] = useState('tr');
  const [ttsVoice, setTtsVoice] = useState('');
  const [ttsSteps, setTtsSteps] = useState(0);
  const [ttsSpeed, setTtsSpeed] = useState(0.0);
  const [ttsSeed, setTtsSeed] = useState(42);
  const [ttsChunkTokens, setTtsChunkTokens] = useState(80);
  const [ttsFirstChunkTokens, setTtsFirstChunkTokens] = useState(45);
  const [ttsMinChunkTokens, setTtsMinChunkTokens] = useState(30);
  const [ttsTolerancePct, setTtsTolerancePct] = useState(20);
  const [ttsPaceMode, setTtsPaceMode] = useState<'just_in_time' | 'burst'>('just_in_time');
  const [ttsTailTrimDb, setTtsTailTrimDb] = useState(-42);
  const [ttsLookaheadSec, setTtsLookaheadSec] = useState(2.0);
  const [ttsPrewarm, setTtsPrewarm] = useState(true);
  const [ttsMode, setTtsMode] = useState<'normal' | 'live_stream'>('live_stream');
  const [ttsBusy, setTtsBusy] = useState(false);
  const [ttsRes, setTtsRes] = useState<any>(null);
  const [ttsChunksLog, setTtsChunksLog] = useState<
    Array<{ index: number; elapsed_ms: number; audio_sec: number; chunk_wall_ms: number; chunk_rtf: number; trimmed_ms: number; buffered_ahead_sec: number; pace_mode: string }>
  >([]);
  const [ttsAudioUrl, setTtsAudioUrl] = useState<string | null>(null);

  // Denoise & VAD
  const [denFile, setDenFile] = useState<File | null>(null);
  const [addNoise, setAddNoise] = useState(0.35);
  const [denBusy, setDenBusy] = useState(false);
  const [denRes, setDenRes] = useState<any>(null);
  const [denInUrl, setDenInUrl] = useState<string | null>(null);
  const [denOutUrl, setDenOutUrl] = useState<string | null>(null);

  // Audio Lab (record raw mic + toggle HPF / AGC2 / GTCRN / VAD / STT combinations)
  const [labRecording, setLabRecording] = useState(false);
  const [labBlob, setLabBlob] = useState<Blob | null>(null);
  const [labRawUrl, setLabRawUrl] = useState<string | null>(null);
  const [labOutUrl, setLabOutUrl] = useState<string | null>(null);
  const [labBusy, setLabBusy] = useState(false);
  const [labRes, setLabRes] = useState<any>(null);
  const [labUseHpf, setLabUseHpf] = useState(true);
  const [labUseAec3, setLabUseAec3] = useState(false);
  const [labRefFile, setLabRefFile] = useState<File | null>(null);
  const [labUseAgc2, setLabUseAgc2] = useState(true);
  const [labUseGtcrn, setLabUseGtcrn] = useState(true);
  const [labUseVad, setLabUseVad] = useState(true);
  const [labRunStt, setLabRunStt] = useState(true);
  const [labCompareRaw, setLabCompareRaw] = useState(true);
  const [labRefText, setLabRefText] = useState('');
  const [labBenchModels, setLabBenchModels] = useState<string[]>([]);
  const [labBenchPresets, setLabBenchPresets] = useState<string[]>(['RAW', 'HPF+AGC2', 'HPF+GTCRN', 'HPF+AGC2+GTCRN']);
  const [labBenchModes, setLabBenchModes] = useState<string[]>(['Normal', 'Live']);
  const [labBenchBusy, setLabBenchBusy] = useState(false);
  const [labBenchRes, setLabBenchRes] = useState<any>(null);

  const [vadThreshold, setVadThreshold] = useState(0.35);
  const [minSpeechMs, setMinSpeechMs] = useState(250);
  const [minSilenceMs, setMinSilenceMs] = useState(100);
  const [speechPadMs, setSpeechPadMs] = useState(30);
  const [endSilenceMs, setEndSilenceMs] = useState(800);
  const [preRollMs, setPreRollMs] = useState(350);
  const [denoiseMode, setDenoiseMode] = useState('full');
  const [aec3, setAec3] = useState(true);
  const [agc2, setAgc2] = useState(true);
  const [hpf, setHpf] = useState(true);
  const [streamDelayMs, setStreamDelayMs] = useState(0);
  const [agc2FixedGain, setAgc2FixedGain] = useState(0.0);
  const [agc2Headroom, setAgc2Headroom] = useState(6.0);
  const [agc2MaxGain, setAgc2MaxGain] = useState(30.0);

  // Duplex & Barge-in
  const [duplexMode, setDuplexMode] = useState<'echo' | 'simultaneous' | 'stt_only' | 'llm'>('echo');
  const [llmUrl, setLlmUrl] = useState('http://localhost:11434/v1/chat/completions');
  const [audioSource, setAudioSource] = useState<'native' | 'browser'>('native');
  const [bargeIn, setBargeIn] = useState(true);
  const [bargeStrategy, setBargeStrategy] = useState('immediate');
  const [bargeMinSpeechMs, setBargeMinSpeechMs] = useState(180);
  const [bargeVadThreshold, setBargeVadThreshold] = useState(0.75);
  const [duplexRunning, setDuplexRunning] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [vadProb, setVadProb] = useState(0);
  const [ttsActive, setTtsActive] = useState(false);
  const [micRms, setMicRms] = useState(0);
  const [duplexSpeakText, setDuplexSpeakText] = useState(
    'Hello, I am speaking continuously via Supertonic 3 so you can test echo cancellation and barge-in interruption strategies.',
  );
  const [bargeBenchBusy, setBargeBenchBusy] = useState(false);
  const [bargeBenchRows, setBargeBenchRows] = useState<any[]>([]);
  const [modelBusy, setModelBusy] = useState<string | null>(null);
  const [catalogFilter, setCatalogFilter] = useState<'all' | 'stt' | 'tts' | 'vad' | 'denoiser'>('all');
  const [catalogSearch, setCatalogSearch] = useState('');

  const micRef = useRef<BrowserMicStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const ttsWsRef = useRef<WebSocket | null>(null);
  const livePlayerRef = useRef<LivePcmPlayer | null>(null);

  const startDragInspector = (e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = inspectorWidth;
    const onMove = (mv: MouseEvent) => {
      setInspectorWidth(Math.max(280, Math.min(620, startW + (mv.clientX - startX))));
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const startDragLog = (e: React.MouseEvent) => {
    e.preventDefault();
    if (logCollapsed) setLogCollapsed(false);
    const startY = e.clientY;
    const startH = logHeight;
    const onMove = (mv: MouseEvent) => {
      setLogHeight(Math.max(90, Math.min(480, startH + (startY - mv.clientY))));
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const addLog = useCallback((msg: string, level: LogEntry['level'] = 'info') => {
    const ts = new Date().toLocaleTimeString('en-GB', { hour12: false });
    setLogs((prev) => [{ ts, level, msg }, ...prev.slice(0, 199)]);
  }, []);

  const refreshInfo = useCallback(async () => {
    const r = await fetch('/api/info');
    const d: WorkbenchInfo = await r.json();
    setInfo(d);
    return d;
  }, []);

  useEffect(() => {
    refreshInfo()
      .then((d) => {
        if (d.models.stt.length > 0 && sttModel === 'auto') setSttModel(d.models.stt[0].filename);
        if (d.models.tts.length > 0 && ttsModel === 'auto') setTtsModel(d.models.tts[0].filename);
        addLog(`Connected: ${d.compute_devices.map((x) => x.name).join(', ')}`, 'ok');
      })
      .catch((e) => addLog(`Backend connection error: ${e}`, 'err'));
    listBrowserMicrophones().then(setBrowserMics).catch(() => {});
  }, [addLog, refreshInfo]);

  // Poll catalog while any download is active
  useEffect(() => {
    const downloading = info?.catalog.some((m) => m.download_state?.status === 'downloading');
    if (!downloading) return;
    const id = setInterval(() => {
      void refreshInfo();
    }, 1500);
    return () => clearInterval(id);
  }, [info, refreshInfo]);

  // Live resource usage (fast on Resources tab, slow elsewhere for top-bar chips)
  const [usage, setUsage] = useState<SystemUsage | null>(null);
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const r = await fetch('/api/system/usage');
        if (r.ok && alive) setUsage(await r.json());
      } catch {
        // backend offline; keep last sample
      }
    };
    void tick();
    const id = setInterval(tick, tab === 'resources' ? 1500 : 4000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [tab]);

  const reloadModel = async (kind: ModelKind) => {
    setModelBusy(kind);
    addLog(`Reloading ${kind.toUpperCase()} with its original config...`);
    try {
      const r = await fetch('/api/models/reload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Reload failed');
      await refreshInfo();
      addLog(`RELOADED ${kind.toUpperCase()}: ${d.meta.filename} -> ${d.meta.active_backend} (${d.meta.load_ms} ms)`, 'ok');
    } catch (e: any) {
      addLog(`Reload ${kind} error: ${e.message}`, 'err');
    } finally {
      setModelBusy(null);
    }
  };

  // --- Model Load / Unload / Download / Delete ---
  const loadModel = async (kind: 'stt' | 'tts' | 'vad' | 'denoiser', overrideFilename?: string) => {
    setModelBusy(kind);
    addLog(`Loading ${kind.toUpperCase()} model...`);
    try {
      const body: Record<string, unknown> = { kind, backend, device_index: deviceIndex, threads };
      if (kind === 'stt') {
        Object.assign(body, {
          model: overrideFilename || sttModel,
          language,
          beam_size: beamSize,
          temperature,
          initial_prompt: initialPrompt,
          flash_attn: flashAttn,
          translate,
          no_timestamps: noTimestamps,
          suppress_blank: suppressBlank,
          qwen_ctx_size: qwenCtxSize,
        });
      } else if (kind === 'tts') {
        Object.assign(body, {
          model: overrideFilename || ttsModel,
          language: ttsLang,
          voice: ttsVoice,
          steps: ttsSteps,
          speed: ttsSpeed,
          seed: ttsSeed,
          stream_chunk_tokens: ttsChunkTokens,
          stream_first_chunk_tokens: ttsFirstChunkTokens,
          stream_min_chunk_tokens: ttsMinChunkTokens,
          stream_chunk_tolerance_pct: ttsTolerancePct,
          prewarm: ttsPrewarm,
        });
      } else if (kind === 'vad') {
        Object.assign(body, {
          model: overrideFilename || 'auto',
          threshold: vadThreshold,
          min_speech_ms: minSpeechMs,
          min_silence_ms: minSilenceMs,
          speech_pad_ms: speechPadMs,
        });
      } else {
        Object.assign(body, { model: overrideFilename || 'auto' });
      }
      const r = await fetch('/api/models/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Load failed');
      await refreshInfo();
      addLog(`LOADED ${kind.toUpperCase()}: ${d.meta.filename} -> ${d.meta.active_backend} (${d.meta.load_ms} ms)`, 'ok');
    } catch (e: any) {
      addLog(`Load ${kind} error: ${e.message}`, 'err');
    } finally {
      setModelBusy(null);
    }
  };

  const unloadModel = async (kind: 'stt' | 'tts' | 'vad' | 'denoiser') => {
    setModelBusy(kind);
    try {
      const r = await fetch('/api/models/unload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind }),
      });
      if (!r.ok) throw new Error('Unload failed');
      await refreshInfo();
      addLog(`UNLOADED ${kind.toUpperCase()} from memory`, 'warn');
    } catch (e: any) {
      addLog(`Unload ${kind} error: ${e.message}`, 'err');
    } finally {
      setModelBusy(null);
    }
  };

  const downloadModel = async (m: CatalogModel) => {
    addLog(`Downloading ${m.filename}...`);
    await fetch('/api/models/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: m.filename }),
    });
    await refreshInfo();
  };

  const deleteModel = async (m: CatalogModel) => {
    await fetch('/api/models/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: m.filename }),
    });
    addLog(`Deleted ${m.filename}`, 'warn');
    await refreshInfo();
  };

  // --- STT Normal & Live ---
  const runNormalStt = async (blobOrFile: Blob | File, filename = 'recording.wav') => {
    setSttBusy(true);
    addLog(`STT transcribe started (${filename})...`);
    try {
      const fd = new FormData();
      fd.append('file', blobOrFile, filename);
      fd.append('model', sttModel);
      fd.append('language', language);
      fd.append('backend', backend);
      fd.append('device_index', String(deviceIndex));
      fd.append('threads', String(threads));
      fd.append('beam_size', String(beamSize));
      fd.append('temperature', String(temperature));
      fd.append('initial_prompt', initialPrompt);
      fd.append('flash_attn', String(flashAttn));
      fd.append('translate', String(translate));
      fd.append('no_timestamps', String(noTimestamps));
      fd.append('suppress_blank', String(suppressBlank));
      fd.append('use_vad', String(sttUseVad));
      fd.append('vad_threshold', String(vadThreshold));
      fd.append('denoise', String(sttDenoise));
      fd.append('use_hpf', String(hpf));
      fd.append('use_agc2', String(agc2));
      fd.append('agc2_fixed_gain_db', String(agc2FixedGain));
      fd.append('agc2_headroom_db', String(agc2Headroom));
      fd.append('agc2_max_gain_db', String(agc2MaxGain));
      fd.append('qwen_context', qwenContext);
      fd.append('qwen_max_tokens', String(qwenMaxTokens));
      fd.append('qwen_top_p', String(qwenTopP));
      fd.append('qwen_ctx_size', String(qwenCtxSize));
      fd.append('balbal_itn', String(balbalItn));
      fd.append('balbal_temperature', String(balbalTemp));
      fd.append('balbal_blank_bias', String(balbalBlankBias));
      const r = await fetch('/api/stt', { method: 'POST', body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'STT failed');
      setSttRes(data);
      addLog(
        `STT done (${data.used_preloaded ? 'warm' : `cold +${data.load_ms}ms`}): ${data.wall_ms} ms | RTF ${data.rtf} | ${data.active_backend}`,
        'ok',
      );
    } catch (e: any) {
      addLog(`STT error: ${e.message}`, 'err');
    } finally {
      setSttBusy(false);
    }
  };

  const toggleSttMic = async () => {
    if (sttRecording) {
      setSttRecording(false);
      setMicRms(0);
      setVadProb(0);
      setIsSpeaking(false);
      if (sttMode === 'live_mic') {
        micRef.current?.stop();
        wsRef.current?.send(JSON.stringify({ cmd: 'stop' }));
        wsRef.current?.close();
        wsRef.current = null;
        addLog('Live STT mic stream stopped', 'warn');
      } else {
        const pcm = micRef.current?.stop() ?? new Float32Array(0);
        if (pcm.length > 0) await runNormalStt(encodeWav16k(pcm, 16000), 'mic_capture.wav');
      }
      return;
    }

    if (sttMode === 'live_mic') {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${location.host}/ws/duplex`);
      wsRef.current = ws;
      setSttLivePartial('');
      setSttLiveFinal([]);
      setSttStreamStats({ step: 0, stepMs: 0, mode: sttStreamMode });
      ws.onopen = () => {
        ws.send(JSON.stringify({
          cmd: 'start',
          config: {
            duplex_mode: 'stt_only',
            audio_io: false,
            stt_model: sttModel,
            language,
            backend,
            stt_stream_mode: sttStreamMode,
            step_ms: stepMs,
            max_window_ms: maxWindowMs,
            align_att_tail_frames: alignAttTail,
            denoise_mode: sttDenoise ? 'stt_only' : 'off',
            aec3: false,
            agc2,
            high_pass_filter: hpf,
            pre_roll_ms: preRollMs,
            stream_delay_ms: streamDelayMs,
            agc2_fixed_gain_db: agc2FixedGain,
            agc2_headroom_db: agc2Headroom,
            agc2_max_gain_db: agc2MaxGain,
            beam_size: beamSize,
            temperature,
            initial_prompt: initialPrompt,
            flash_attn: flashAttn,
            vad_threshold: vadThreshold,
            min_speech_ms: minSpeechMs,
            end_silence_ms: endSilenceMs,
            qwen_context: qwenContext,
            qwen_max_tokens: qwenMaxTokens,
            qwen_top_p: qwenTopP,
            qwen_ctx_size: qwenCtxSize,
            balbal_itn: balbalItn,
            balbal_temperature: balbalTemp,
            balbal_blank_bias: balbalBlankBias,
          },
        }));
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'status' && msg.state === 'running') {
          setSttStreamStats({ step: 0, stepMs: 0, mode: msg.stt_stream_mode || sttStreamMode });
          addLog(`Live STT session ready in ${msg.init_ms} ms (mode=${msg.stt_stream_mode || sttStreamMode})`, 'ok');
        } else if (msg.type === 'partial') {
          setSttLivePartial(msg.text || '');
          setSttStreamStats({
            step: msg.step ?? 0,
            stepMs: msg.step_elapsed_ms ?? 0,
            mode: msg.stream_mode || sttStreamMode,
          });
        } else if (msg.type === 'utterance') {
          setSttLivePartial('');
          if (msg.text) {
            setSttLiveFinal((prev) => [...prev, msg.text]);
            addLog(`STT Final (${msg.language}): "${msg.text}"`, 'ok');
          }
        } else if (msg.type === 'speech_state') {
          setIsSpeaking(!!msg.speaking);
        } else if (msg.type === 'vad_level') {
          setVadProb(Number(msg.prob ?? 0));
        }
      };
      const mic = new BrowserMicStream();
      micRef.current = mic;
      await mic.start((chunk, rms) => {
        setMicRms(rms);
        if (ws.readyState === WebSocket.OPEN) ws.send(chunk.buffer);
      }, selectedMicId || undefined);
      setSttRecording(true);
      addLog('Live STT mic streaming started...');
    } else {
      const mic = new BrowserMicStream();
      micRef.current = mic;
      await mic.start((_c, rms) => setMicRms(rms), selectedMicId || undefined);
      setSttRecording(true);
      addLog('Recording normal mic sample...');
    }
  };

  // --- TTS Normal & Live Streaming Audio Playback ---
  const runTts = async () => {
    if (!ttsText.trim()) return;
    if (ttsMode === 'normal') {
      setTtsBusy(true);
      addLog(`TTS normal synthesize (${ttsLang}, steps=${ttsSteps || 'auto'})...`);
      try {
        const r = await fetch('/api/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: ttsModel,
            text: ttsText,
            language: ttsLang,
            voice: ttsVoice,
            steps: ttsSteps,
            speed: ttsSpeed,
            seed: ttsSeed,
            stream_chunk_tokens: ttsChunkTokens,
            stream_first_chunk_tokens: ttsFirstChunkTokens,
            stream_min_chunk_tokens: ttsMinChunkTokens,
            stream_chunk_tolerance_pct: ttsTolerancePct,
            prewarm: ttsPrewarm,
            backend,
            device_index: deviceIndex,
            threads,
            streaming_mode: false,
          }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'TTS failed');
        setTtsRes(data);
        setTtsChunksLog([]);
        if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
        setTtsAudioUrl(b64ToAudioUrl(data.wav_base64));
        addLog(
          `TTS done (${data.used_preloaded ? 'warm' : `cold +${data.load_ms}ms`}): ${data.wall_ms} ms | audio=${data.audio_sec}s | RTF=${data.rtf}`,
          'ok',
        );
      } catch (e: any) {
        addLog(`TTS error: ${e.message}`, 'err');
      } finally {
        setTtsBusy(false);
      }
      return;
    }

    // Live Streaming TTS over WebSocket -> real-time WebAudio chunk playback!
    setTtsBusy(true);
    setTtsRes(null);
    setTtsChunksLog([]);
    addLog(`TTS Live Stream started (${ttsLang}, chunk=${ttsChunkTokens}, first=${ttsFirstChunkTokens}, pace=${ttsPaceMode}, buffer=${ttsLookaheadSec}s)...`);
    const player = new LivePcmPlayer();
    player.warmUp(44100);
    livePlayerRef.current = player;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/tts-live`);
    ttsWsRef.current = ws;

    let lastMetaSr = 44100;
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      ws.send(JSON.stringify({
        cmd: 'speak',
        model: ttsModel,
        text: ttsText,
        language: ttsLang,
        voice: ttsVoice,
        steps: ttsSteps,
        speed: ttsSpeed,
        seed: ttsSeed,
        stream_chunk_tokens: ttsChunkTokens,
        stream_first_chunk_tokens: ttsFirstChunkTokens,
        stream_min_chunk_tokens: ttsMinChunkTokens,
        stream_chunk_tolerance_pct: ttsTolerancePct,
        pace_mode: ttsPaceMode,
        trim_tail_db: ttsTailTrimDb,
        trim_keep_ms: 40,
        jit_lookahead_sec: ttsLookaheadSec,
        prewarm: ttsPrewarm,
        backend,
        device_index: deviceIndex,
        threads,
      }));
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'chunk_meta') {
          lastMetaSr = msg.sample_rate;
          setTtsChunksLog((prev) => [
            ...prev,
            {
              index: msg.index,
              elapsed_ms: msg.elapsed_ms,
              audio_sec: msg.audio_sec ?? 0,
              chunk_wall_ms: msg.chunk_wall_ms ?? msg.elapsed_ms,
              chunk_rtf: msg.chunk_rtf ?? 0,
              trimmed_ms: msg.trimmed_ms ?? 0,
              buffered_ahead_sec: msg.buffered_ahead_sec ?? 0,
              pace_mode: msg.pace_mode ?? ttsPaceMode,
            },
          ]);
          addLog(`TTS chunk #${msg.index} at ${msg.elapsed_ms} ms (${msg.audio_sec ?? '?'}s, RTF=${msg.chunk_rtf ?? '?'})`);
        } else if (msg.type === 'done') {
          setTtsRes(msg);
          const blob = player.getCombinedWavBlob();
          if (blob) {
            if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
            setTtsAudioUrl(URL.createObjectURL(blob));
          }
          addLog(
            `TTS Live Stream done (${msg.used_preloaded ? 'warm' : `cold +${msg.load_ms}ms`}): TTFA=${msg.ttfa_ms} ms | total=${msg.wall_ms} ms | RTF=${msg.rtf}`,
            'ok',
          );
          setTtsBusy(false);
          ws.close();
        } else if (msg.type === 'error') {
          addLog(`TTS stream error: ${msg.message}`, 'err');
          setTtsBusy(false);
          ws.close();
        }
      } else {
        const samples = new Float32Array(ev.data as ArrayBuffer);
        player.enqueue(samples, lastMetaSr);
      }
    };
  };

  // --- Denoise ---
  const runDenoise = async () => {
    if (!denFile) return;
    setDenBusy(true);
    addLog(`GTCRN Denoise running (noise=${addNoise.toFixed(2)})...`);
    try {
      const fd = new FormData();
      fd.append('file', denFile);
      fd.append('add_noise_level', String(addNoise));
      const r = await fetch('/api/denoise', { method: 'POST', body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Denoise failed');
      setDenRes(data);
      if (denInUrl) URL.revokeObjectURL(denInUrl);
      if (denOutUrl) URL.revokeObjectURL(denOutUrl);
      setDenInUrl(b64ToAudioUrl(data.input_wav_base64));
      setDenOutUrl(b64ToAudioUrl(data.denoised_wav_base64));
      addLog(`GTCRN done (${data.used_preloaded ? 'warm' : 'cold'}): ${data.wall_ms} ms | RTF=${data.rtf}`, 'ok');
    } catch (e: any) {
      addLog(`GTCRN error: ${e.message}`, 'err');
    } finally {
      setDenBusy(false);
    }
  };

  // --- Audio Lab ---
  const toggleLabRecord = async () => {
    if (labRecording) {
      setLabRecording(false);
      setMicRms(0);
      const pcm = micRef.current?.stop() ?? new Float32Array(0);
      if (pcm.length > 0) {
        const wav = encodeWav16k(pcm, 16000);
        setLabBlob(wav);
        if (labRawUrl) URL.revokeObjectURL(labRawUrl);
        setLabRawUrl(URL.createObjectURL(wav));
        setLabRes(null);
        addLog(`Audio Lab recorded ${(pcm.length / 16000).toFixed(2)}s sample`, 'ok');
      }
      return;
    }
    const mic = new BrowserMicStream();
    micRef.current = mic;
    await mic.start((_c, rms) => setMicRms(rms), selectedMicId || undefined);
    setLabRecording(true);
    addLog('Audio Lab recording started...');
  };

  const runAudioLab = async () => {
    if (!labBlob) return;
    setLabBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', labBlob, 'lab_sample.wav');
      if (labUseAec3 && labRefFile) fd.append('ref_file', labRefFile);
      fd.append('use_hpf', String(labUseHpf));
      fd.append('use_aec3', String(labUseAec3));
      fd.append('stream_delay_ms', String(streamDelayMs));
      fd.append('use_agc2', String(labUseAgc2));
      fd.append('use_gtcrn', String(labUseGtcrn));
      fd.append('use_vad', String(labUseVad));
      fd.append('vad_threshold', String(vadThreshold));
      fd.append('agc2_fixed_gain_db', String(agc2FixedGain));
      fd.append('agc2_headroom_db', String(agc2Headroom));
      fd.append('agc2_max_gain_db', String(agc2MaxGain));
      fd.append('qwen_context', qwenContext);
      fd.append('qwen_max_tokens', String(qwenMaxTokens));
      fd.append('qwen_top_p', String(qwenTopP));
      fd.append('qwen_ctx_size', String(qwenCtxSize));
      fd.append('balbal_itn', String(balbalItn));
      fd.append('balbal_temperature', String(balbalTemp));
      fd.append('balbal_blank_bias', String(balbalBlankBias));
      fd.append('run_stt', String(labRunStt));
      fd.append('compare_raw_stt', String(labCompareRaw));
      fd.append('reference_text', labRefText);
      fd.append('stt_model', sttModel);
      fd.append('language', language);
      fd.append('backend', backend);
      const r = await fetch('/api/audio-lab', { method: 'POST', body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Audio Lab failed');
      setLabRes(data);
      if (labRawUrl) URL.revokeObjectURL(labRawUrl);
      if (labOutUrl) URL.revokeObjectURL(labOutUrl);
      setLabRawUrl(b64ToAudioUrl(data.input_wav_base64));
      setLabOutUrl(b64ToAudioUrl(data.output_wav_base64));
      addLog(
        `Audio Lab [${data.applied.join('+') || 'RAW'}]: ${data.wall_ms} ms | ${data.in_rms_db} -> ${data.out_rms_db} dBFS`,
        'ok',
      );
    } catch (e: any) {
      addLog(`Audio Lab error: ${e.message}`, 'err');
    } finally {
      setLabBusy(false);
    }
  };

  const runAudioLabBench = async () => {
    if (!labBlob || labBenchModels.length === 0 || labBenchPresets.length === 0 || labBenchModes.length === 0) return;
    setLabBenchBusy(true);
    addLog(`Audio Lab Benchmark started (${labBenchModels.length} models × ${labBenchPresets.length} DSP × ${labBenchModes.length} modes)...`);
    try {
      const fd = new FormData();
      fd.append('file', labBlob, 'lab_sample.wav');
      fd.append('models_json', JSON.stringify(labBenchModels));
      fd.append('presets_json', JSON.stringify(labBenchPresets));
      fd.append('modes_json', JSON.stringify(labBenchModes));
      fd.append('reference_text', labRefText);
      fd.append('language', language);
      fd.append('backend', backend);
      fd.append('stt_stream_mode', sttStreamMode);
      fd.append('step_ms', String(stepMs));
      fd.append('end_silence_ms', String(endSilenceMs));
      fd.append('pre_roll_ms', String(preRollMs));
      fd.append('vad_threshold', String(vadThreshold));
      fd.append('agc2_fixed_gain_db', String(agc2FixedGain));
      fd.append('agc2_headroom_db', String(agc2Headroom));
      fd.append('agc2_max_gain_db', String(agc2MaxGain));
      fd.append('qwen_context', qwenContext);
      fd.append('qwen_max_tokens', String(qwenMaxTokens));
      fd.append('qwen_top_p', String(qwenTopP));
      fd.append('qwen_ctx_size', String(qwenCtxSize));
      fd.append('balbal_itn', String(balbalItn));
      fd.append('balbal_temperature', String(balbalTemp));
      fd.append('balbal_blank_bias', String(balbalBlankBias));
      const r = await fetch('/api/audio-lab-bench', { method: 'POST', body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Audio Lab Benchmark failed');
      setLabBenchRes(data);
      addLog(`Audio Lab Benchmark done: ${data.results?.length || 0} runs ranked.`, 'ok');
    } catch (e: any) {
      addLog(`Audio Lab Benchmark error: ${e.message}`, 'err');
    } finally {
      setLabBenchBusy(false);
    }
  };

  // --- Duplex & Barge-in ---
  const startDuplex = async () => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/duplex`);
    wsRef.current = ws;
    setSttLivePartial('');
    setSttLiveFinal([]);

    ws.onopen = async () => {
      ws.send(JSON.stringify({
        cmd: 'start',
        config: {
          duplex_mode: duplexMode,
          llm_url: llmUrl,
          audio_io: audioSource === 'native',
          capture_device_index: nativeCapIdx,
          playback_device_index: nativePlayIdx,
          stt_model: sttModel,
          tts_model: ttsModel,
          language,
          backend,
          stt_stream_mode: sttStreamMode,
          step_ms: stepMs,
          max_window_ms: maxWindowMs,
          align_att_tail_frames: alignAttTail,
          denoise_mode: denoiseMode,
          aec3,
          agc2,
          high_pass_filter: hpf,
          stream_delay_ms: streamDelayMs,
          agc2_fixed_gain_db: agc2FixedGain,
          agc2_headroom_db: agc2Headroom,
          agc2_max_gain_db: agc2MaxGain,
          vad_threshold: vadThreshold,
          min_speech_ms: minSpeechMs,
          min_silence_ms: minSilenceMs,
          speech_pad_ms: speechPadMs,
          end_silence_ms: endSilenceMs,
          pre_roll_ms: preRollMs,
          barge_in: bargeIn,
          barge_in_strategy: bargeStrategy,
          barge_in_min_speech_ms: bargeMinSpeechMs,
          barge_in_vad_threshold: bargeVadThreshold,
          tts_steps: ttsSteps,
          tts_speed: ttsSpeed,
          tts_voice: ttsVoice,
          tts_language: ttsLang,
          tts_seed: ttsSeed,
          stream_chunk_tokens: ttsChunkTokens,
          stream_first_chunk_tokens: ttsFirstChunkTokens,
          stream_min_chunk_tokens: ttsMinChunkTokens,
          stream_chunk_tolerance_pct: ttsTolerancePct,
          prewarm: ttsPrewarm,
          beam_size: beamSize,
          temperature,
          initial_prompt: initialPrompt,
          flash_attn: flashAttn,
        },
      }));
      if (audioSource === 'browser') {
        const mic = new BrowserMicStream();
        micRef.current = mic;
        await mic.start((chunk, rms) => {
          setMicRms(rms);
          if (ws.readyState === WebSocket.OPEN) ws.send(chunk.buffer);
        }, selectedMicId || undefined);
      }
      setDuplexRunning(true);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'status' && msg.state === 'running') {
        addLog(`Duplex started (${msg.duplex_mode}/${audioSource}, init=${msg.init_ms} ms, barge=${bargeStrategy})`, 'ok');
      } else if (msg.type === 'speech_state') {
        setIsSpeaking(!!msg.speaking);
        addLog(`VAD speaking=${msg.speaking} tts_active=${msg.tts_active}`);
      } else if (msg.type === 'vad_level') {
        setVadProb(Number(msg.prob ?? 0));
      } else if (msg.type === 'partial') {
        setSttLivePartial(msg.text || '');
      } else if (msg.type === 'utterance') {
        setSttLivePartial('');
        if (msg.text) {
          setSttLiveFinal((prev) => [...prev, msg.text]);
          addLog(`UTTERANCE (${msg.language}): "${msg.text}"`, 'ok');
        }
      } else if (msg.type === 'tts_start') {
        setTtsActive(true);
        addLog(`TTS_START: "${msg.text}"`);
      } else if (msg.type === 'tts_end') {
        setTtsActive(false);
        addLog(`TTS_END (${msg.wall_ms} ms)`, 'ok');
      } else if (msg.type === 'barge_in') {
        addLog(`BARGE_IN (${msg.source})`, 'warn');
      } else if (msg.type === 'llm_reply') {
        addLog(`LLM_REPLY: "${msg.text}"`, 'ok');
      } else if (msg.type === 'error') {
        addLog(`ERROR: ${msg.message}`, 'err');
      }
    };
  };

  const stopDuplex = () => {
    micRef.current?.stop();
    setMicRms(0);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ cmd: 'stop' }));
      wsRef.current.close();
    }
    wsRef.current = null;
    setDuplexRunning(false);
    setIsSpeaking(false);
    setTtsActive(false);
    addLog('Duplex session stopped', 'warn');
  };

  const runBargeBench = async () => {
    setBargeBenchBusy(true);
    addLog('Running 4-strategy Barge-in A/B benchmark...');
    try {
      const r = await fetch('/api/barge-in-benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          barge_in_min_speech_ms: bargeMinSpeechMs,
          barge_in_vad_threshold: bargeVadThreshold,
          vad_threshold: vadThreshold,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Benchmark failed');
      setBargeBenchRows(data.strategies || []);
      addLog('Barge-in A/B benchmark completed', 'ok');
    } catch (e: any) {
      addLog(`Benchmark error: ${e.message}`, 'err');
    } finally {
      setBargeBenchBusy(false);
    }
  };

  const renderLoadBar = (kind: 'stt' | 'tts' | 'vad' | 'denoiser') => {
    const loaded = info?.loaded_models?.[kind];
    return (
      <div className="section" style={{ borderColor: loaded ? 'rgba(59,130,246,0.45)' : undefined }}>
        <div className="section-hdr">
          <span><Power size={11} style={{ verticalAlign: -2, marginRight: 4 }} />{kind.toUpperCase()} Memory State</span>
          <span style={{ color: loaded ? 'var(--ok)' : 'var(--muted)' }}>
            {loaded ? `LOADED (${loaded.load_ms} ms)` : 'UNLOADED'}
          </span>
        </div>
        {loaded && (
          <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: '#a1a1aa', marginBottom: 8 }}>
            {loaded.filename} · {loaded.active_backend}
            {loaded.size_mb ? ` · ${loaded.size_mb} MB` : ''}
          </div>
        )}
        <div className="row-2">
          <button className="btn sm primary" disabled={modelBusy === kind} onClick={() => loadModel(kind)}>
            {modelBusy === kind ? 'Loading...' : loaded ? 'Reload' : 'Load Model'}
          </button>
          <button className="btn sm danger" disabled={!loaded || modelBusy === kind} onClick={() => unloadModel(kind)}>
            Unload
          </button>
        </div>
      </div>
    );
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          {tab !== 'models' && tab !== 'resources' && (
            <button
              className="btn sm"
              onClick={() => setInspectorOpen((v) => !v)}
              title={inspectorOpen ? 'Hide Inspector' : 'Show Inspector'}
            >
              {inspectorOpen ? <PanelLeftClose size={14} /> : <PanelLeftOpen size={14} />}
            </button>
          )}
          <span className="brand-dot" />
          <span>AssistVoxFlow</span>
          <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: 13 }}>Workbench</span>
        </div>

        <nav className="tabs">
          <button className={`tab-btn ${tab === 'stt' ? 'active' : ''}`} onClick={() => setTab('stt')}>
            <Mic size={14} /> STT
          </button>
          <button className={`tab-btn ${tab === 'tts' ? 'active' : ''}`} onClick={() => setTab('tts')}>
            <Volume2 size={14} /> TTS
          </button>
          <button className={`tab-btn ${tab === 'denoise' ? 'active' : ''}`} onClick={() => setTab('denoise')}>
            <AudioWaveform size={14} /> Denoise &amp; VAD
          </button>
          <button className={`tab-btn ${tab === 'audiolab' ? 'active' : ''}`} onClick={() => setTab('audiolab')}>
            <Sliders size={14} /> Audio Lab
          </button>
          <button className={`tab-btn ${tab === 'duplex' ? 'active' : ''}`} onClick={() => setTab('duplex')}>
            <Radio size={14} /> Duplex &amp; Barge-in
          </button>
          <button className={`tab-btn ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>
            <HardDrive size={14} /> Models ({info?.catalog.filter((m) => m.downloaded).length ?? 0}/{info?.catalog.length ?? 0})
          </button>
          <button className={`tab-btn ${tab === 'resources' ? 'active' : ''}`} onClick={() => setTab('resources')}>
            <Cpu size={14} /> Resources
          </button>
        </nav>

        <div className="hw-strip">
          {usage && (
            <span className="chip" title={`PID ${usage.process.pid} · ${usage.process.threads} threads`}>
              RAM {fmtMb(usage.process.rss_mb)} · CPU {usage.process.cpu_pct ?? '—'}%
              {usage.gpus[0] ? ` · VRAM ${fmtMb(usage.gpus[0].mem_used_mb)}` : ''}
            </span>
          )}
          {(['stt', 'tts', 'vad', 'denoiser'] as const).map((k) =>
            info?.loaded_models?.[k] ? (
              <span key={k} className="chip loaded">
                {k.toUpperCase()}: ON{info.loaded_models[k]?.size_mb ? ` (${info.loaded_models[k]?.size_mb} MB)` : ''}
              </span>
            ) : null,
          )}
          {info?.compute_devices.map((d) => (
            <span key={d.index} className={`chip ${d.type === 'gpu' ? 'gpu' : ''}`}>
              {d.name} ({d.type})
            </span>
          ))}
        </div>
      </header>

      <div className="main-body">
        <div className="workspace">
          {/* LEFT INSPECTOR (resizable & collapsible, hidden on Models tab) */}
          {tab !== 'models' && tab !== 'resources' && inspectorOpen && (
            <>
              <aside className="inspector" style={{ width: inspectorWidth }}>
              {tab === 'stt' && renderLoadBar('stt')}
              {tab === 'tts' && renderLoadBar('tts')}
              {(tab === 'denoise' || tab === 'audiolab') && (
                <>
                  {renderLoadBar('denoiser')}
                  {renderLoadBar('vad')}
                </>
              )}

              <div className="section">
                <div className="section-hdr">
                  <span><Cpu size={11} style={{ verticalAlign: -2, marginRight: 4 }} />Compute &amp; Backend</span>
                </div>
                <div className="row-2">
                  <div className="field">
                    <label>Backend</label>
                    <select value={backend} onChange={(e) => setBackend(e.target.value)}>
                      {(info?.options.backends || ['auto', 'vulkan', 'gpu', 'cpu']).map((b) => (
                        <option key={b} value={b}>{b}</option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label>Language</label>
                    <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                      {(info?.options.languages || ['auto', 'tr', 'en']).map((l) => (
                        <option key={l} value={l}>{l}</option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="row-2">
                  <div className="field">
                    <label>Device Index</label>
                    <input type="number" value={deviceIndex} onChange={(e) => setDeviceIndex(Number(e.target.value))} />
                  </div>
                  <div className="field">
                    <label>Threads (0=auto)</label>
                    <input type="number" min={0} max={64} value={threads} onChange={(e) => setThreads(Number(e.target.value))} />
                  </div>
                </div>
              </div>

              {(tab === 'stt' || tab === 'duplex') && (
                <div className="section">
                  <div className="section-hdr">
                    <span><Sliders size={11} style={{ verticalAlign: -2, marginRight: 4 }} />{isBalbalStt ? 'Balbal ONNX Tuning' : isQwenStt ? 'Qwen3-ASR Tuning' : 'Whisper STT Tuning'}</span>
                  </div>
                  <div className="field">
                    <label>Model</label>
                    <select value={sttModel} onChange={(e) => setSttModel(e.target.value)}>
                      <option value="auto">auto (policy)</option>
                      {info?.models.stt.map((m) => (
                        <option key={m.filename} value={m.filename}>{m.filename} ({m.size_mb} MB)</option>
                      ))}
                    </select>
                  </div>

                  {isBalbalStt ? (
                    <>
                      <div className="row-2">
                        <div className="field">
                          <label>Temperature <span className="val">{balbalTemp.toFixed(2)}</span></label>
                          <input type="range" min={0.5} max={2.0} step={0.05} value={balbalTemp} onChange={(e) => setBalbalTemp(Number(e.target.value))} />
                        </div>
                        <div className="field">
                          <label>Blank Bias <span className="val">{balbalBlankBias.toFixed(2)}</span></label>
                          <input type="range" min={-2.0} max={2.0} step={0.1} value={balbalBlankBias} onChange={(e) => setBalbalBlankBias(Number(e.target.value))} />
                        </div>
                      </div>
                      <div className="field">
                        <label>Live Step ms (0=1200ms)</label>
                        <input type="number" min={0} step={100} value={stepMs} onChange={(e) => setStepMs(Number(e.target.value))} />
                      </div>
                      <div className="check-row"><span>ITN Digits (sayı → rakam)</span><input type="checkbox" checked={balbalItn} onChange={(e) => setBalbalItn(e.target.checked)} /></div>
                    </>
                  ) : !isQwenStt ? (
                    <>
                      <div className="row-2">
                        <div className="field">
                          <label>Stream Mode</label>
                          <select value={sttStreamMode} onChange={(e) => setSttStreamMode(e.target.value)}>
                            {(info?.options.stt_stream_modes || ['none', 'auto', 'local_agreement', 'align_att']).map((m) => (
                              <option key={m} value={m}>{m}</option>
                            ))}
                          </select>
                        </div>
                        <div className="field">
                          <label>Beam Size (0=greedy, max 8)</label>
                          <input type="number" min={0} max={8} value={beamSize} onChange={(e) => setBeamSize(Math.min(8, Math.max(0, Number(e.target.value))))} />
                        </div>
                      </div>
                      <div className="row-2">
                        <div className="field">
                          <label>Temperature <span className="val">{temperature.toFixed(2)}</span></label>
                          <input type="range" min={0} max={1} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
                        </div>
                        <div className="field">
                          <label>Stream Step ms (0=auto)</label>
                          <input type="number" min={0} step={100} value={stepMs} title="0=auto (GPU 450ms / iGPU 1000ms / CPU 1400ms)" onChange={(e) => setStepMs(Number(e.target.value))} />
                        </div>
                      </div>
                      <div className="field">
                        <label>Initial Prompt</label>
                        <input type="text" placeholder="Optional vocab hint..." value={initialPrompt} onChange={(e) => setInitialPrompt(e.target.value)} />
                      </div>
                      <div className="row-2">
                        <div className="field">
                          <label>Stream Window (ms)</label>
                          <input type="number" min={3000} max={30000} step={1000} value={maxWindowMs} onChange={(e) => setMaxWindowMs(Number(e.target.value))} />
                        </div>
                        <div className="field">
                          <label>AlignAtt Tail (0=auto)</label>
                          <input type="number" min={0} max={100} value={alignAttTail} onChange={(e) => setAlignAttTail(Number(e.target.value))} />
                        </div>
                      </div>
                      <div className="check-row"><span>Flash Attention</span><input type="checkbox" checked={flashAttn} onChange={(e) => setFlashAttn(e.target.checked)} /></div>
                      <div className="check-row"><span>Suppress Blank</span><input type="checkbox" checked={suppressBlank} onChange={(e) => setSuppressBlank(e.target.checked)} /></div>
                      <div className="check-row"><span>Translate to EN</span><input type="checkbox" checked={translate} onChange={(e) => setTranslate(e.target.checked)} /></div>
                      <div className="check-row"><span>No Timestamps</span><input type="checkbox" checked={noTimestamps} onChange={(e) => setNoTimestamps(e.target.checked)} /></div>
                    </>
                  ) : (
                    <>
                      <div className="row-2">
                        <div className="field">
                          <label>Max New Tokens</label>
                          <input type="number" min={16} max={2048} step={32} value={qwenMaxTokens} onChange={(e) => setQwenMaxTokens(Number(e.target.value))} />
                        </div>
                        <div className="field">
                          <label>Context Size (ctx)</label>
                          <input type="number" min={1024} max={16384} step={512} value={qwenCtxSize} onChange={(e) => setQwenCtxSize(Number(e.target.value))} />
                        </div>
                      </div>
                      <div className="row-2">
                        <div className="field">
                          <label>Temperature <span className="val">{temperature.toFixed(2)}</span></label>
                          <input type="range" min={0} max={1} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
                        </div>
                        <div className="field">
                          <label>Top-P <span className="val">{qwenTopP.toFixed(2)}</span></label>
                          <input type="range" min={0.1} max={1} step={0.05} value={qwenTopP} onChange={(e) => setQwenTopP(Number(e.target.value))} />
                        </div>
                      </div>
                      <div className="field">
                        <label>Live Step ms (0=1200ms)</label>
                        <input type="number" min={0} step={100} value={stepMs} onChange={(e) => setStepMs(Number(e.target.value))} />
                      </div>
                      <div className="field">
                        <label>Context / Domain Hint</label>
                        <input type="text" placeholder="Optional vocab or domain context..." value={qwenContext} onChange={(e) => setQwenContext(e.target.value)} />
                      </div>
                    </>
                  )}
                </div>
              )}

              {(tab === 'tts' || tab === 'duplex') && (
                <div className="section">
                  <div className="section-hdr">
                    <span><Volume2 size={11} style={{ verticalAlign: -2, marginRight: 4 }} />Supertonic 3 Quality</span>
                  </div>
                  <div className="field">
                    <label>Model</label>
                    <select value={ttsModel} onChange={(e) => setTtsModel(e.target.value)}>
                      <option value="auto">auto (policy)</option>
                      {info?.models.tts.map((m) => (
                        <option key={m.filename} value={m.filename}>{m.filename} ({m.size_mb} MB)</option>
                      ))}
                    </select>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>Language</label>
                      <select value={ttsLang} onChange={(e) => setTtsLang(e.target.value)}>
                        {['tr', 'en', 'de', 'fr', 'es', 'ja', 'ko'].map((l) => (
                          <option key={l} value={l}>{l}</option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label>Voice</label>
                      <select value={ttsVoice} onChange={(e) => setTtsVoice(e.target.value)}>
                        {(info?.options.tts_voices || ['', 'F1', 'F2', 'F3', 'F4', 'F5', 'M1', 'M2', 'M3', 'M4', 'M5']).map((v) => (
                          <option key={v} value={v}>{v || 'default'}</option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>Diffusion Steps (0=auto)</label>
                      <input type="number" min={0} max={32} value={ttsSteps} onChange={(e) => setTtsSteps(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>Speed <span className="val">{ttsSpeed.toFixed(2)}</span></label>
                      <input type="range" min={0} max={2} step={0.05} value={ttsSpeed} onChange={(e) => setTtsSpeed(Number(e.target.value))} />
                    </div>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>Seed</label>
                      <input type="number" value={ttsSeed} onChange={(e) => setTtsSeed(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>Chunk Tokens (80)</label>
                      <input type="number" min={0} step={10} value={ttsChunkTokens} onChange={(e) => setTtsChunkTokens(Number(e.target.value))} />
                    </div>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>First Chunk (45)</label>
                      <input type="number" min={0} step={5} value={ttsFirstChunkTokens} onChange={(e) => setTtsFirstChunkTokens(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>Min Chunk (30)</label>
                      <input type="number" min={0} step={5} value={ttsMinChunkTokens} onChange={(e) => setTtsMinChunkTokens(Number(e.target.value))} />
                    </div>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>Tolerance % (20)</label>
                      <input type="number" min={0} max={100} step={5} value={ttsTolerancePct} onChange={(e) => setTtsTolerancePct(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>Stream Pacing</label>
                      <select value={ttsPaceMode} onChange={(e) => setTtsPaceMode(e.target.value as any)}>
                        <option value="just_in_time">Just-in-Time (Low CPU/GPU)</option>
                        <option value="burst">Burst (Max Throughput)</option>
                      </select>
                    </div>
                  </div>
                  <div className="row-2">
                    <div className="field">
                      <label>Tail Trim dB (0=off)</label>
                      <input type="number" min={-80} max={0} step={2} value={ttsTailTrimDb} onChange={(e) => setTtsTailTrimDb(Number(e.target.value))} />
                    </div>
                    <div className="field">
                      <label>Buffer Ahead (s)</label>
                      <input type="number" min={0} max={10} step={0.5} value={ttsLookaheadSec} onChange={(e) => setTtsLookaheadSec(Number(e.target.value))} />
                    </div>
                  </div>
                  <div className="check-row"><span>Prewarm Shader/Graph</span><input type="checkbox" checked={ttsPrewarm} onChange={(e) => setTtsPrewarm(e.target.checked)} /></div>
                </div>
              )}

              {tab === 'stt' && (
                <div className="section">
                  <div className="section-hdr">
                    <span><Activity size={11} style={{ verticalAlign: -2, marginRight: 4 }} />Live VAD &amp; Endpointing</span>
                  </div>
                  <div className="field">
                    <label>VAD Threshold <span className="val">{vadThreshold.toFixed(2)}</span></label>
                    <input type="range" min={0.1} max={0.95} step={0.05} value={vadThreshold} onChange={(e) => setVadThreshold(Number(e.target.value))} />
                  </div>
                  <div className="row-2">
                    <div className="field"><label>End Silence (ms)</label><input type="number" min={150} step={50} value={endSilenceMs} onChange={(e) => setEndSilenceMs(Number(e.target.value))} /></div>
                    <div className="field"><label>Min Speech (ms)</label><input type="number" min={50} step={25} value={minSpeechMs} onChange={(e) => setMinSpeechMs(Number(e.target.value))} /></div>
                  </div>
                  <div className="check-row"><span>High-Pass Filter (&lt;80Hz)</span><input type="checkbox" checked={hpf} onChange={(e) => setHpf(e.target.checked)} /></div>
                  <div className="check-row"><span>WebRTC AGC2 (Gain)</span><input type="checkbox" checked={agc2} onChange={(e) => setAgc2(e.target.checked)} /></div>
                  <div className="check-row"><span>WebRTC AEC3 (Live)</span><input type="checkbox" checked={aec3} onChange={(e) => setAec3(e.target.checked)} /></div>
                </div>
              )}

              {(tab === 'denoise' || tab === 'duplex') && (
                <div className="section">
                  <div className="section-hdr">
                    <span><Activity size={11} style={{ verticalAlign: -2, marginRight: 4 }} />VAD, GTCRN &amp; WebRTC AP</span>
                  </div>
                  <div className="field">
                    <label>VAD Threshold <span className="val">{vadThreshold.toFixed(2)}</span></label>
                    <input type="range" min={0.1} max={0.95} step={0.05} value={vadThreshold} onChange={(e) => setVadThreshold(Number(e.target.value))} />
                  </div>
                  <div className="row-2">
                    <div className="field"><label>End Silence (ms)</label><input type="number" min={100} step={50} value={endSilenceMs} onChange={(e) => setEndSilenceMs(Number(e.target.value))} /></div>
                    <div className="field"><label>Pre-roll (ms)</label><input type="number" min={0} step={50} value={preRollMs} onChange={(e) => setPreRollMs(Number(e.target.value))} /></div>
                  </div>
                  <div className="row-2">
                    <div className="field"><label>Min Speech (ms)</label><input type="number" min={50} step={25} value={minSpeechMs} onChange={(e) => setMinSpeechMs(Number(e.target.value))} /></div>
                    <div className="field"><label>Min Silence (ms)</label><input type="number" min={25} step={25} value={minSilenceMs} onChange={(e) => setMinSilenceMs(Number(e.target.value))} /></div>
                  </div>
                  <div className="field">
                    <label>GTCRN Denoise Mode</label>
                    <select value={denoiseMode} onChange={(e) => setDenoiseMode(e.target.value)}>
                      {(info?.options.denoise_modes || ['off', 'vad_only', 'stt_only', 'full']).map((m) => (
                        <option key={m} value={m}>{m}</option>
                      ))}
                    </select>
                  </div>
                  <div className="check-row"><span>WebRTC AEC3</span><input type="checkbox" checked={aec3} onChange={(e) => setAec3(e.target.checked)} /></div>
                  <div className="check-row"><span>WebRTC AGC2</span><input type="checkbox" checked={agc2} onChange={(e) => setAgc2(e.target.checked)} /></div>
                  <div className="check-row"><span>High-Pass Filter (&lt;80Hz)</span><input type="checkbox" checked={hpf} onChange={(e) => setHpf(e.target.checked)} /></div>
                  <div className="row-2" style={{ marginTop: 6 }}>
                    <div className="field"><label>Delay (ms)</label><input type="number" min={0} step={10} value={streamDelayMs} onChange={(e) => setStreamDelayMs(Number(e.target.value))} /></div>
                    <div className="field"><label>AGC2 Fixed dB</label><input type="number" min={0} step={1} value={agc2FixedGain} onChange={(e) => setAgc2FixedGain(Number(e.target.value))} /></div>
                  </div>
                  <div className="row-2">
                    <div className="field"><label>Headroom (dB)</label><input type="number" min={0} step={1} value={agc2Headroom} onChange={(e) => setAgc2Headroom(Number(e.target.value))} /></div>
                    <div className="field"><label>Max Gain (dB)</label><input type="number" min={0} step={2} value={agc2MaxGain} onChange={(e) => setAgc2MaxGain(Number(e.target.value))} /></div>
                  </div>
                  <div className="field" style={{ marginTop: 6 }}>
                    <label>Speech Pad (ms)</label>
                    <input type="number" min={0} step={10} value={speechPadMs} onChange={(e) => setSpeechPadMs(Number(e.target.value))} />
                  </div>
                </div>
              )}
              </aside>
              <div className="resizer-v" onMouseDown={startDragInspector} title="Drag to resize inspector" />
            </>
          )}

          {/* MAIN STAGE */}
          <main className="stage">
            {tab === 'stt' && (
              <>
                <div className="panel">
                  <div className="panel-title">
                    <span>Speech-to-Text — Normal &amp; Live Streaming</span>
                    <span className={`vad-pill ${isSpeaking ? 'speaking' : ''}`}>
                      {isSpeaking ? 'VAD: SPEECH' : 'IDLE'}{micRms > 0 && ` | RMS ${micRms.toFixed(3)}`}
                    </span>
                  </div>
                  <div className="row-2" style={{ marginBottom: 10 }}>
                    <div className="field">
                      <label>Execution Mode</label>
                      <select value={sttMode} onChange={(e) => setSttMode(e.target.value as any)} disabled={sttRecording}>
                        <option value="normal">Normal (Record or File → Transcribe)</option>
                        <option value="live_mic">Live Streaming (Real-time Mic → Partial/Final)</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>Browser Microphone</label>
                      <select value={selectedMicId} onChange={(e) => setSelectedMicId(e.target.value)} disabled={sttRecording}>
                        <option value="">Default System Microphone</option>
                        {browserMics.map((m) => (
                          <option key={m.deviceId} value={m.deviceId}>{m.label}</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <button className={`btn ${sttRecording ? 'danger' : 'primary'}`} onClick={toggleSttMic} disabled={sttBusy}>
                      {sttRecording ? <><Square size={13} /> Stop Mic</> : <><Mic size={13} /> {sttMode === 'live_mic' ? 'Start Live Mic Stream' : 'Record Sample'}</>}
                    </button>
                    {sttMode === 'normal' && (
                      <>
                        <label className="btn" style={{ cursor: 'pointer' }}>
                          <Upload size={13} /> {sttFile ? sttFile.name : 'Choose WAV'}
                          <input type="file" accept=".wav,audio/wav" hidden onChange={(e) => setSttFile(e.target.files?.[0] || null)} />
                        </label>
                        <button className="btn ok" disabled={!sttFile || sttBusy || sttRecording} onClick={() => sttFile && runNormalStt(sttFile, sttFile.name)}>
                          <Play size={13} /> Transcribe File
                        </button>
                      </>
                    )}
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: '#a1a1aa' }}>
                      <input type="checkbox" checked={sttUseVad} onChange={(e) => setSttUseVad(e.target.checked)} /> Silero VAD
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: '#a1a1aa' }}>
                      <input type="checkbox" checked={sttDenoise} onChange={(e) => setSttDenoise(e.target.checked)} /> GTCRN Denoise
                    </label>
                  </div>
                  <AudioSpectrum
                    analyser={micRef.current?.analyser ?? null}
                    active={sttRecording}
                    speaking={isSpeaking}
                    vadProb={sttMode === 'live_mic' ? vadProb : null}
                    vadThreshold={vadThreshold}
                    label={sttMode === 'live_mic' ? 'Live Mic Spectrum & VAD' : 'Mic Capture Spectrum'}
                  />
                </div>

                {sttRes && sttMode === 'normal' && (
                  <div className="metrics-grid">
                    <div className="metric-card"><div className="k">Backend</div><div className="v" style={{ fontSize: 12 }}>{sttRes.active_backend}</div></div>
                    <div className="metric-card"><div className="k">Cache</div><div className="v">{sttRes.used_preloaded ? 'WARM' : `COLD (${sttRes.load_ms}ms)`}</div></div>
                    <div className="metric-card"><div className="k">Audio</div><div className="v">{sttRes.audio_sec} s</div></div>
                    <div className="metric-card"><div className="k">Inference</div><div className="v">{sttRes.wall_ms} ms</div></div>
                    <div className="metric-card"><div className="k">RTF</div><div className="v">{sttRes.rtf}</div></div>
                    <div className="metric-card"><div className="k">Language</div><div className="v">{sttRes.detected_language}</div></div>
                  </div>
                )}

                <div className="panel" style={{ flex: 1 }}>
                  <div className="panel-title">
                    <span>Transcript Output</span>
                    {sttMode === 'live_mic' && sttStreamStats && (
                      <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--muted)' }}>
                        mode={sttStreamStats.mode} · step #{sttStreamStats.step} · {sttStreamStats.stepMs} ms
                      </span>
                    )}
                  </div>
                  <div className="transcript-box" style={{ minHeight: 170 }}>
                    {sttMode === 'live_mic' ? (
                      <>
                        {sttLiveFinal.map((line, i) => <div key={i}>{line}</div>)}
                        {sttLivePartial && <div className="partial-line">{sttLivePartial}</div>}
                        {sttLiveFinal.length === 0 && !sttLivePartial && <span style={{ color: 'var(--muted)' }}>Start Live Mic Stream to see real-time partial &amp; final transcripts...</span>}
                      </>
                    ) : (
                      sttRes?.text || <span style={{ color: 'var(--muted)' }}>Record a sample or upload a WAV file to transcribe.</span>
                    )}
                  </div>
                </div>
              </>
            )}

            {tab === 'tts' && (
              <>
                <div className="panel">
                  <div className="panel-title">
                    <span>Supertonic 3 Text-to-Speech — Normal &amp; Live Audio Streaming</span>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      <button
                        className="btn sm"
                        onClick={() => {
                          setTtsLang('tr');
                          setTtsText('Merhaba, ben AssistVoxFlow. Gerçek zamanlı, çevrimdışı sesli asistan altyapısıyım.');
                        }}
                      >
                        TR Sample
                      </button>
                      <button
                        className="btn sm"
                        onClick={() => {
                          setTtsLang('en');
                          setTtsText('Hello, this is AssistVoxFlow running offline with hardware-accelerated Supertonic 3 synthesis.');
                        }}
                      >
                        EN Sample
                      </button>
                      <select style={{ width: 280 }} value={ttsMode} onChange={(e) => setTtsMode(e.target.value as any)} disabled={ttsBusy}>
                        <option value="live_stream">Live Audio Stream (Instant Chunk Playback)</option>
                        <option value="normal">Normal Batch Synthesis (WAV Output)</option>
                      </select>
                    </div>
                  </div>
                  <textarea value={ttsText} onChange={(e) => setTtsText(e.target.value)} />
                  <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
                    <button className="btn primary" onClick={runTts} disabled={ttsBusy || !ttsText.trim()}>
                      <Play size={13} /> {ttsBusy ? 'Streaming / Synthesizing...' : ttsMode === 'live_stream' ? 'Stream & Play Live' : 'Synthesize WAV'}
                    </button>
                    {ttsBusy && ttsMode === 'live_stream' && (
                      <button
                        className="btn danger"
                        onClick={() => {
                          if (ttsWsRef.current?.readyState === WebSocket.OPEN) {
                            ttsWsRef.current.send(JSON.stringify({ cmd: 'stop' }));
                          }
                          livePlayerRef.current?.stop();
                          ttsWsRef.current?.close();
                          setTtsBusy(false);
                          addLog('TTS stream stopped & cancelled by user', 'warn');
                        }}
                      >
                        <Square size={13} /> Stop Playback
                      </button>
                    )}
                    {ttsAudioUrl && (
                      <a className="btn" href={ttsAudioUrl} download="assistvoxflow_tts.wav" style={{ textDecoration: 'none' }}>
                        <Download size={13} /> Download WAV
                      </a>
                    )}
                  </div>
                </div>

                {ttsRes && (
                  <div className="metrics-grid">
                    <div className="metric-card"><div className="k">Backend</div><div className="v" style={{ fontSize: 12 }}>{ttsRes.active_backend}</div></div>
                    <div className="metric-card"><div className="k">Cache</div><div className="v">{ttsRes.used_preloaded ? 'WARM' : `COLD (${ttsRes.load_ms}ms)`}</div></div>
                    <div className="metric-card"><div className="k">TTFA</div><div className="v">{ttsRes.ttfa_ms} ms</div></div>
                    <div className="metric-card"><div className="k">Total Wall</div><div className="v">{ttsRes.wall_ms} ms</div></div>
                    <div className="metric-card"><div className="k">RTF</div><div className="v">{ttsRes.rtf}</div></div>
                    <div className="metric-card"><div className="k">Audio / Chunks</div><div className="v">{ttsRes.audio_sec}s / {ttsRes.chunks}</div></div>
                  </div>
                )}

                {ttsChunksLog.length > 0 && (
                  <div className="panel">
                    <div className="panel-title">
                      <span>Live Chunk Timeline</span>
                      <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--muted)' }}>
                        {ttsChunksLog.length} chunks · pace={ttsChunksLog[0]?.pace_mode}
                      </span>
                    </div>
                    <AudioSpectrum
                      analyser={livePlayerRef.current?.analyser ?? null}
                      active={ttsBusy && ttsMode === 'live_stream'}
                      speaking={ttsBusy && ttsMode === 'live_stream'}
                      label="TTS Output Spectrum"
                    />
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontFamily: 'var(--mono)', fontSize: 11 }}>
                      <thead>
                        <tr style={{ color: 'var(--muted)', textAlign: 'left', borderBottom: '1px solid var(--border)' }}>
                          <th style={{ padding: '4px 6px' }}>#</th>
                          <th style={{ padding: '4px 6px' }}>Arrived</th>
                          <th style={{ padding: '4px 6px' }}>Audio</th>
                          <th style={{ padding: '4px 6px' }}>Synth Wall</th>
                          <th style={{ padding: '4px 6px' }}>Chunk RTF</th>
                          <th style={{ padding: '4px 6px' }}>Tail Trim</th>
                          <th style={{ padding: '4px 6px' }}>Buffer</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ttsChunksLog.map((c) => (
                          <tr key={c.index} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '4px 6px' }}>{c.index}</td>
                            <td style={{ padding: '4px 6px' }}>{c.elapsed_ms} ms</td>
                            <td style={{ padding: '4px 6px' }}>{c.audio_sec}s</td>
                            <td style={{ padding: '4px 6px' }}>{c.chunk_wall_ms} ms</td>
                            <td style={{ padding: '4px 6px' }}>{c.chunk_rtf}</td>
                            <td style={{ padding: '4px 6px' }}>{c.trimmed_ms} ms</td>
                            <td style={{ padding: '4px 6px' }}>{c.buffered_ahead_sec}s</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {ttsAudioUrl && (
                  <div className="panel">
                    <div className="panel-title"><span>Synthesized Audio Replay</span></div>
                    <audio controls src={ttsAudioUrl} />
                  </div>
                )}
              </>
            )}

            {tab === 'denoise' && (
              <>
                <div className="panel">
                  <div className="panel-title"><span>GTCRN Neural Denoiser A/B Tester</span></div>
                  <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
                    <label className="btn" style={{ cursor: 'pointer' }}>
                      <Upload size={13} /> {denFile ? denFile.name : 'Choose WAV File'}
                      <input type="file" accept=".wav,audio/wav" hidden onChange={(e) => setDenFile(e.target.files?.[0] || null)} />
                    </label>
                    <div style={{ width: 230 }}>
                      <label style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: '#a1a1aa' }}>
                        <span>Inject Synthetic Noise</span>
                        <span style={{ fontFamily: 'var(--mono)', color: 'var(--text)' }}>{addNoise.toFixed(2)}</span>
                      </label>
                      <input type="range" min={0} max={0.8} step={0.05} value={addNoise} onChange={(e) => setAddNoise(Number(e.target.value))} />
                    </div>
                    <button className="btn primary" disabled={!denFile || denBusy} onClick={runDenoise}>
                      <AudioWaveform size={13} /> {denBusy ? 'Processing...' : 'Run GTCRN Denoise'}
                    </button>
                  </div>
                </div>

                {denRes && (
                  <div className="row-2">
                    <div className="panel">
                      <div className="panel-title"><span>Input (Noisy) Audio</span></div>
                      {denInUrl && <audio controls src={denInUrl} />}
                    </div>
                    <div className="panel">
                      <div className="panel-title"><span>Denoised Output ({denRes.wall_ms} ms | RTF {denRes.rtf})</span></div>
                      {denOutUrl && <audio controls src={denOutUrl} />}
                    </div>
                  </div>
                )}
              </>
            )}

            {tab === 'audiolab' && (
              <>
                <div className="panel">
                  <div className="panel-title">
                    <span>Audio Lab — Record, Toggle FX Combinations &amp; Listen</span>
                    <span className="vad-pill">
                      {labRecording ? 'RECORDING' : labBlob ? 'SAMPLE READY' : 'NO SAMPLE'}
                      {micRms > 0 && ` | RMS ${micRms.toFixed(3)}`}
                    </span>
                  </div>

                  <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap', marginBottom: 12 }}>
                    <button className={`btn ${labRecording ? 'danger' : 'primary'}`} onClick={toggleLabRecord}>
                      {labRecording ? <Square size={13} /> : <Mic size={13} />}
                      {labRecording ? 'Stop Recording' : 'Record Mic Sample'}
                    </button>
                    <label className="btn" style={{ cursor: 'pointer' }}>
                      <Upload size={13} /> Upload WAV
                      <input
                        type="file"
                        accept=".wav,audio/wav"
                        hidden
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (!f) return;
                          setLabBlob(f);
                          if (labRawUrl) URL.revokeObjectURL(labRawUrl);
                          setLabRawUrl(URL.createObjectURL(f));
                          setLabRes(null);
                        }}
                      />
                    </label>
                    <select style={{ width: 220 }} value={selectedMicId} onChange={(e) => setSelectedMicId(e.target.value)} disabled={labRecording}>
                      <option value="">Default Browser Microphone</option>
                      {browserMics.map((m) => (
                        <option key={m.deviceId} value={m.deviceId}>{m.label}</option>
                      ))}
                    </select>
                  </div>

                  <AudioSpectrum
                    analyser={micRef.current?.analyser ?? null}
                    active={labRecording}
                    speaking={labRecording}
                    label="Mic Capture Spectrum"
                  />

                  <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginTop: 12, padding: '10px 12px', background: 'var(--bg)', borderRadius: 6, border: '1px solid var(--border)' }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labUseHpf} onChange={(e) => setLabUseHpf(e.target.checked)} />
                      High-Pass Filter (&lt;80 Hz)
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labUseAec3} onChange={(e) => setLabUseAec3(e.target.checked)} />
                      WebRTC AEC3 (Echo)
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labUseAgc2} onChange={(e) => setLabUseAgc2(e.target.checked)} />
                      WebRTC AGC2 (Gain)
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labUseGtcrn} onChange={(e) => setLabUseGtcrn(e.target.checked)} />
                      GTCRN Neural Denoise
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labUseVad} onChange={(e) => setLabUseVad(e.target.checked)} />
                      Silero VAD Check
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                      <input type="checkbox" checked={labRunStt} onChange={(e) => setLabRunStt(e.target.checked)} />
                      Also Transcribe (STT)
                    </label>
                    {labRunStt && (
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                        <input type="checkbox" checked={labCompareRaw} onChange={(e) => setLabCompareRaw(e.target.checked)} />
                        Compare Raw vs DSP
                      </label>
                    )}
                  </div>

                  {labRunStt && (
                    <div className="field" style={{ marginTop: 10 }}>
                      <label>Reference Text (Söylediğin metin — WER / CER ve hata analizi için)</label>
                      <textarea
                        rows={2}
                        placeholder="Örn: Bugün hava çok güzel, dışarı çıkıp biraz yürüyüş yapalım."
                        value={labRefText}
                        onChange={(e) => setLabRefText(e.target.value)}
                      />
                    </div>
                  )}

                  <div style={{ marginTop: 12, display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                    <button className="btn primary" disabled={!labBlob || labBusy || labRecording} onClick={runAudioLab}>
                      <Play size={13} /> {labBusy ? 'Processing...' : 'Process & Compare'}
                    </button>
                    {labUseAec3 && (
                      <label className="btn sm" style={{ cursor: 'pointer' }}>
                        <Upload size={12} /> {labRefFile ? `Ref: ${labRefFile.name}` : 'Optional Echo Ref WAV'}
                        <input type="file" accept=".wav,audio/wav" hidden onChange={(e) => setLabRefFile(e.target.files?.[0] || null)} />
                      </label>
                    )}
                  </div>
                </div>

                {labRes && (
                  <div className="metrics-grid">
                    <div className="metric-card"><div className="k">Applied FX</div><div className="v" style={{ fontSize: 13 }}>{labRes.applied.length ? labRes.applied.join(' + ') : 'RAW (None)'}</div></div>
                    <div className="metric-card"><div className="k">Wall Time</div><div className="v">{labRes.wall_ms} ms</div></div>
                    <div className="metric-card"><div className="k">RMS Level</div><div className="v">{labRes.in_rms_db} → {labRes.out_rms_db} dB</div></div>
                    <div className="metric-card"><div className="k">Peak Level</div><div className="v">{labRes.in_peak_db} → {labRes.out_peak_db} dB</div></div>
                    {labRes.vad_speech !== null && (
                      <div className="metric-card"><div className="k">VAD Speech</div><div className="v" style={{ color: labRes.vad_speech ? 'var(--ok)' : 'var(--warn)' }}>{labRes.vad_speech ? 'DETECTED' : 'SILENCE'}</div></div>
                    )}
                  </div>
                )}

                {(labRawUrl || labOutUrl) && (
                  <div className="row-2">
                    <div className="panel">
                      <div className="panel-title">
                        <span>1. Original Recording</span>
                        {labRawUrl && <a className="btn sm" href={labRawUrl} download="original.wav" style={{ textDecoration: 'none' }}><Download size={12} /> WAV</a>}
                      </div>
                      {labRawUrl ? <audio controls src={labRawUrl} /> : <span style={{ color: 'var(--muted)' }}>No recording yet.</span>}
                    </div>
                    <div className="panel">
                      <div className="panel-title">
                        <span>2. Processed Output ({labRes?.applied?.join(' + ') || 'Waiting'})</span>
                        {labOutUrl && <a className="btn sm" href={labOutUrl} download="processed.wav" style={{ textDecoration: 'none' }}><Download size={12} /> WAV</a>}
                      </div>
                      {labOutUrl ? <audio controls src={labOutUrl} /> : <span style={{ color: 'var(--muted)' }}>Click &quot;Process &amp; Compare&quot; to listen.</span>}
                    </div>
                  </div>
                )}

                {labRes?.stt_text !== null && labRes?.stt_text !== undefined && (
                  <div className={labRes.raw_stt_text !== null && labRes.raw_stt_text !== undefined ? 'row-2' : ''}>
                    {labRes.raw_stt_text !== null && labRes.raw_stt_text !== undefined && (
                      <div className="panel">
                        <div className="panel-title">
                          <span>RAW Audio STT ({labRes.raw_stt_lang})</span>
                          {labRes.raw_stt_metrics && (
                            <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent)' }}>
                              WER {labRes.raw_stt_metrics.wer_pct}% · CER {labRes.raw_stt_metrics.cer_pct}% (Sub:{labRes.raw_stt_metrics.subs} Del:{labRes.raw_stt_metrics.dels} Ins:{labRes.raw_stt_metrics.ins})
                            </span>
                          )}
                        </div>
                        <div className="transcript-box" style={{ minHeight: 80 }}>
                          {labRes.raw_stt_text || <span style={{ color: 'var(--muted)' }}>(Empty transcript)</span>}
                        </div>
                      </div>
                    )}
                    <div className="panel">
                      <div className="panel-title">
                        <span>{labRes.applied?.length ? `Processed Audio STT (${labRes.stt_lang})` : `STT Output (${labRes.stt_lang})`}</span>
                        {labRes.stt_metrics && (
                          <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--ok)' }}>
                            WER {labRes.stt_metrics.wer_pct}% · CER {labRes.stt_metrics.cer_pct}% (Sub:{labRes.stt_metrics.subs} Del:{labRes.stt_metrics.dels} Ins:{labRes.stt_metrics.ins})
                          </span>
                        )}
                      </div>
                      <div className="transcript-box" style={{ minHeight: 80 }}>
                        {labRes.stt_text || <span style={{ color: 'var(--muted)' }}>(Empty transcript)</span>}
                      </div>
                    </div>
                  </div>
                )}

                <div className="panel">
                  <div className="panel-title">
                    <span>Multi-Model &amp; DSP Matrix Benchmark</span>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button className="btn sm" onClick={() => setLabBenchModels((info?.models.stt || []).map((m) => m.filename))}>Tümünü Seç</button>
                      <button className="btn sm" onClick={() => setLabBenchModels([])}>Temizle</button>
                    </div>
                  </div>

                  <div style={{ marginBottom: 10 }}>
                    <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 6 }}>1. Karşılaştırılacak STT Modelleri ({labBenchModels.length} seçili):</div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      {(info?.models.stt || []).map((m) => {
                        const checked = labBenchModels.includes(m.filename);
                        return (
                          <label
                            key={m.filename}
                            style={{
                              display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, padding: '4px 8px',
                              borderRadius: 6, border: `1px solid ${checked ? 'var(--accent)' : 'var(--border)'}`,
                              background: checked ? 'rgba(99,102,241,0.12)' : 'var(--bg)', cursor: 'pointer',
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => setLabBenchModels((prev) => e.target.checked ? [...prev, m.filename] : prev.filter((x) => x !== m.filename))}
                            />
                            <span>{m.filename}</span>
                          </label>
                        );
                      })}
                    </div>
                  </div>

                  <div style={{ marginBottom: 12 }}>
                    <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 6 }}>2. Ses İyileştirme Kombinasyonları ({labBenchPresets.length} seçili):</div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      {['RAW', 'HPF', 'HPF+AGC2', 'HPF+GTCRN', 'AGC2+GTCRN', 'HPF+AGC2+GTCRN'].map((pName) => {
                        const checked = labBenchPresets.includes(pName);
                        return (
                          <label
                            key={pName}
                            style={{
                              display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, padding: '4px 8px',
                              borderRadius: 6, border: `1px solid ${checked ? 'var(--ok)' : 'var(--border)'}`,
                              background: checked ? 'rgba(34,197,94,0.12)' : 'var(--bg)', cursor: 'pointer',
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => setLabBenchPresets((prev) => e.target.checked ? [...prev, pName] : prev.filter((x) => x !== pName))}
                            />
                            <span>{pName}</span>
                          </label>
                        );
                      })}
                    </div>
                  </div>

                  <div style={{ marginBottom: 12 }}>
                    <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 6 }}>3. Çalışma Modu (Normal Offline vs Live Streaming Sim):</div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      {['Normal', 'Live'].map((mLabel) => {
                        const checked = labBenchModes.includes(mLabel);
                        return (
                          <label
                            key={mLabel}
                            style={{
                              display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, padding: '4px 8px',
                              borderRadius: 6, border: `1px solid ${checked ? 'var(--warn)' : 'var(--border)'}`,
                              background: checked ? 'rgba(245,158,11,0.12)' : 'var(--bg)', cursor: 'pointer',
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => setLabBenchModes((prev) => e.target.checked ? [...prev, mLabel] : prev.filter((x) => x !== mLabel))}
                            />
                            <span>{mLabel === 'Normal' ? 'Normal (Offline WAV)' : 'Live (Streaming Sim)'}</span>
                          </label>
                        );
                      })}
                    </div>
                  </div>

                  <button
                    className="btn primary"
                    disabled={!labBlob || labBenchBusy || labRecording || labBenchModels.length === 0 || labBenchPresets.length === 0 || labBenchModes.length === 0}
                    onClick={runAudioLabBench}
                  >
                    <Play size={13} /> {labBenchBusy ? 'Running Sequential Benchmark...' : `Run Benchmark (${labBenchModels.length} × ${labBenchPresets.length} × ${labBenchModes.length} = ${labBenchModels.length * labBenchPresets.length * labBenchModes.length} tests)`}
                  </button>

                  {labBenchRes && (
                    <div style={{ marginTop: 14, overflowX: 'auto' }}>
                      <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 6 }}>
                        Audio: {labBenchRes.audio_sec}s · Raw RMS {labBenchRes.in_rms_db} dB · Peak {labBenchRes.in_peak_db} dB
                      </div>
                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left', color: 'var(--muted)' }}>
                            <th style={{ padding: '6px 8px' }}>#</th>
                            <th style={{ padding: '6px 8px' }}>Model</th>
                            <th style={{ padding: '6px 8px' }}>Mod</th>
                            <th style={{ padding: '6px 8px' }}>DSP</th>
                            {labBenchRes.has_reference && <th style={{ padding: '6px 8px' }}>Doğruluk</th>}
                            {labBenchRes.has_reference && <th style={{ padding: '6px 8px' }}>WER / CER</th>}
                            {labBenchRes.has_reference && <th style={{ padding: '6px 8px' }}>S / D / I</th>}
                            <th style={{ padding: '6px 8px' }}>STT ms (RTF)</th>
                            <th style={{ padding: '6px 8px' }}>Backend</th>
                            <th style={{ padding: '6px 8px' }}>Transkript</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(labBenchRes.results || []).map((r: any, idx: number) => (
                            <tr
                              key={`${r.model}-${r.mode}-${r.preset}-${idx}`}
                              style={{
                                borderBottom: '1px solid var(--border)',
                                background: idx === 0 && !r.error ? 'rgba(34,197,94,0.08)' : undefined,
                              }}
                            >
                              <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)' }}>{idx + 1}</td>
                              <td style={{ padding: '6px 8px', fontWeight: idx === 0 ? 600 : 400 }}>{r.model}</td>
                              <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)', fontSize: 11 }}>{r.mode}</td>
                              <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)', fontSize: 11 }}>{r.preset}</td>
                              {labBenchRes.has_reference && (
                                <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)', color: idx === 0 ? 'var(--ok)' : undefined, fontWeight: 600 }}>
                                  {r.accuracy_pct !== undefined ? `${r.accuracy_pct}%` : '-'}
                                </td>
                              )}
                              {labBenchRes.has_reference && (
                                <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)' }}>
                                  {r.wer_pct !== undefined ? `${r.wer_pct}% / ${r.cer_pct}%` : '-'}
                                </td>
                              )}
                              {labBenchRes.has_reference && (
                                <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)', fontSize: 11 }}>
                                  {r.subs !== undefined ? `${r.subs} / ${r.dels} / ${r.ins}` : '-'}
                                </td>
                              )}
                              <td style={{ padding: '6px 8px', fontFamily: 'var(--mono)' }}>
                                {r.error ? 'ERR' : `${r.stt_ms} (${r.rtf})`}
                              </td>
                              <td style={{ padding: '6px 8px', fontSize: 11, color: 'var(--muted)' }}>{r.active_backend || '-'}</td>
                              <td style={{ padding: '6px 8px', maxWidth: 340 }}>
                                {r.error ? <span style={{ color: 'var(--err)' }}>{r.error}</span> : (r.text || <span style={{ color: 'var(--muted)' }}>(boş)</span>)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </>
            )}

            {tab === 'duplex' && (
              <>
                <div className="panel">
                  <div className="panel-title">
                    <span>Full-Duplex Live Session &amp; Barge-in</span>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                      <span className={`vad-pill ${isSpeaking ? 'speaking' : ttsActive ? 'tts' : ''}`}>
                        {isSpeaking ? 'VAD: SPEECH' : ttsActive ? 'TTS: SPEAKING' : 'IDLE'}
                        {micRms > 0 && ` | RMS ${micRms.toFixed(3)}`}
                      </span>
                      {!duplexRunning ? (
                        <button className="btn primary" onClick={startDuplex}><Radio size={13} /> Start Duplex</button>
                      ) : (
                        <button className="btn danger" onClick={stopDuplex}><Square size={13} /> Stop Duplex</button>
                      )}
                    </div>
                  </div>

                  <AudioSpectrum
                    analyser={micRef.current?.analyser ?? null}
                    active={duplexRunning && audioSource === 'browser'}
                    speaking={isSpeaking}
                    vadProb={duplexRunning ? vadProb : null}
                    vadThreshold={vadThreshold}
                    label="Duplex Mic Spectrum & VAD"
                  />

                  <div className="row-2" style={{ marginBottom: 8 }}>
                    <div className="field">
                      <label>Duplex Loop Mode (No LLM needed)</label>
                      <select value={duplexMode} onChange={(e) => setDuplexMode(e.target.value as any)} disabled={duplexRunning}>
                        <option value="echo">Echo / Repeat-Back (STT → TTS → Barge-in)</option>
                        <option value="simultaneous">Simultaneous Stress (Manual TTS + Live Mic)</option>
                        <option value="stt_only">Live STT Only</option>
                        <option value="llm">Optional Local LLM Endpoint</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>Audio I/O Source</label>
                      <select value={audioSource} onChange={(e) => setAudioSource(e.target.value as any)} disabled={duplexRunning}>
                        <option value="native">Native Miniaudio (Hardware AEC3 + Low Latency)</option>
                        <option value="browser">Browser Mic (WebAudio → WebSocket PCM)</option>
                      </select>
                    </div>
                  </div>

                  {audioSource === 'native' ? (
                    <div className="row-2" style={{ marginBottom: 8 }}>
                      <div className="field">
                        <label>Native Capture Mic</label>
                        <select value={nativeCapIdx} onChange={(e) => setNativeCapIdx(Number(e.target.value))} disabled={duplexRunning}>
                          <option value={-1}>System Default Capture</option>
                          {info?.audio_devices.capture.map((a) => (
                            <option key={a.index} value={a.index}>[{a.index}] {a.name}</option>
                          ))}
                        </select>
                      </div>
                      <div className="field">
                        <label>Native Playback Speaker</label>
                        <select value={nativePlayIdx} onChange={(e) => setNativePlayIdx(Number(e.target.value))} disabled={duplexRunning}>
                          <option value={-1}>System Default Playback</option>
                          {info?.audio_devices.playback.map((a) => (
                            <option key={a.index} value={a.index}>[{a.index}] {a.name}</option>
                          ))}
                        </select>
                      </div>
                    </div>
                  ) : (
                    <div className="field" style={{ marginBottom: 8 }}>
                      <label>Browser Microphone</label>
                      <select value={selectedMicId} onChange={(e) => setSelectedMicId(e.target.value)} disabled={duplexRunning}>
                        <option value="">Default Browser Microphone</option>
                        {browserMics.map((m) => (
                          <option key={m.deviceId} value={m.deviceId}>{m.label}</option>
                        ))}
                      </select>
                    </div>
                  )}

                  {duplexMode === 'llm' && (
                    <div className="field" style={{ marginBottom: 8 }}>
                      <label>OpenAI-compatible Local LLM URL</label>
                      <input type="text" value={llmUrl} onChange={(e) => setLlmUrl(e.target.value)} disabled={duplexRunning} />
                    </div>
                  )}

                  <div className="row-2" style={{ marginBottom: 8 }}>
                    <div className="field">
                      <label>Barge-in Strategy</label>
                      <select value={bargeStrategy} onChange={(e) => setBargeStrategy(e.target.value)} disabled={duplexRunning}>
                        <option value="immediate">immediate (First 32 ms speech frame)</option>
                        <option value="sustained">sustained (Continuous speech &gt;= min_ms)</option>
                        <option value="high_threshold">high_threshold (Raise VAD threshold during TTS)</option>
                        <option value="stt_confirmed">stt_confirmed (Interrupt only on real STT text)</option>
                      </select>
                    </div>
                    <div className="row-2">
                      <div className="field">
                        <label>Sustained Min (ms)</label>
                        <input type="number" min={32} step={32} value={bargeMinSpeechMs} onChange={(e) => setBargeMinSpeechMs(Number(e.target.value))} disabled={duplexRunning} />
                      </div>
                      <div className="field">
                        <label>TTS VAD Thr <span className="val">{bargeVadThreshold.toFixed(2)}</span></label>
                        <input type="range" min={0.5} max={0.95} step={0.05} value={bargeVadThreshold} onChange={(e) => setBargeVadThreshold(Number(e.target.value))} disabled={duplexRunning} />
                      </div>
                    </div>
                  </div>

                  <div className="check-row" style={{ marginBottom: 8 }}>
                    <span>Enable Barge-in Interruption</span>
                    <input type="checkbox" checked={bargeIn} onChange={(e) => setBargeIn(e.target.checked)} disabled={duplexRunning} />
                  </div>

                  <div style={{ display: 'flex', gap: 8 }}>
                    <input type="text" value={duplexSpeakText} onChange={(e) => setDuplexSpeakText(e.target.value)} />
                    <button className="btn ok" disabled={!duplexRunning} onClick={() => wsRef.current?.send(JSON.stringify({ cmd: 'speak', text: duplexSpeakText }))}>
                      <Volume2 size={13} /> Speak
                    </button>
                    <button className="btn danger" disabled={!duplexRunning} onClick={() => wsRef.current?.send(JSON.stringify({ cmd: 'interrupt' }))}>
                      Interrupt
                    </button>
                  </div>
                </div>

                <div className="panel">
                  <div className="panel-title"><span>Live Transcript Stream</span></div>
                  <div className="transcript-box" style={{ minHeight: 110 }}>
                    {sttLiveFinal.map((t, i) => <div key={i}>{t}</div>)}
                    {sttLivePartial && <div className="partial-line">{sttLivePartial}</div>}
                    {sttLiveFinal.length === 0 && !sttLivePartial && <span style={{ color: 'var(--muted)' }}>Start duplex session to see real-time partial &amp; final transcripts...</span>}
                  </div>
                </div>

                <div className="panel">
                  <div className="panel-title">
                    <span>Deterministic Barge-in Strategy A/B Benchmark (64 ms Blip vs Real Speech)</span>
                    <button className="btn primary" onClick={runBargeBench} disabled={bargeBenchBusy}>
                      <Zap size={13} /> {bargeBenchBusy ? 'Running A/B...' : 'Compare All 4 Strategies'}
                    </button>
                  </div>
                  {bargeBenchRows.length > 0 && (
                    <table className="bench">
                      <thead>
                        <tr>
                          <th>Strategy</th>
                          <th>64 ms Blip Trigger</th>
                          <th>TTS Return (ms)</th>
                          <th>Total Eval (ms)</th>
                          <th>Captured Interruption</th>
                        </tr>
                      </thead>
                      <tbody>
                        {bargeBenchRows.map((r) => (
                          <tr key={r.strategy}>
                            <td>{r.strategy}</td>
                            <td style={{ color: r.blip_triggered_interrupt ? 'var(--warn)' : 'var(--ok)' }}>
                              {String(r.blip_triggered_interrupt)}
                            </td>
                            <td>{r.tts_return_ms}</td>
                            <td>{r.total_eval_ms}</td>
                            <td>{r.captured_utterance}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </>
            )}

            {tab === 'resources' && (
              <>
                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="k">Process RAM (RSS)</div>
                    <div className="v">{fmtMb(usage?.process.rss_mb)}</div>
                    <UsageBar pct={usage ? (usage.process.rss_mb / Math.max(1, usage.system.ram_total_mb)) * 100 : 0} />
                  </div>
                  <div className="metric-card">
                    <div className="k">Process CPU</div>
                    <div className="v">{usage?.process.cpu_pct ?? '—'}%</div>
                    <UsageBar pct={usage?.process.cpu_pct_norm} />
                    <div className="sub">{usage?.process.cpu_pct_norm ?? '—'}% of {usage?.system.cpu_count ?? '?'} cores</div>
                  </div>
                  <div className="metric-card">
                    <div className="k">Process Threads</div>
                    <div className="v">{usage?.process.threads ?? '—'}</div>
                    <div className="sub">PID {usage?.process.pid ?? '—'}</div>
                  </div>
                  <div className="metric-card">
                    <div className="k">System RAM</div>
                    <div className="v">{fmtMb(usage?.system.ram_used_mb)} / {fmtMb(usage?.system.ram_total_mb)}</div>
                    <UsageBar pct={usage ? (usage.system.ram_used_mb / Math.max(1, usage.system.ram_total_mb)) * 100 : 0} />
                  </div>
                  <div className="metric-card">
                    <div className="k">System CPU</div>
                    <div className="v">{usage?.system.cpu_pct ?? '—'}%</div>
                    <UsageBar pct={usage?.system.cpu_pct} />
                    <div className="sub">load {usage?.system.load_avg?.join(' / ') ?? '—'}</div>
                  </div>
                  {usage?.gpus.map((g) => (
                    <div className="metric-card" key={g.index}>
                      <div className="k">GPU{g.index} · {g.name}</div>
                      <div className="v">{fmtMb(g.mem_used_mb)} / {fmtMb(g.mem_total_mb)}</div>
                      <UsageBar pct={g.mem_total_mb ? ((g.mem_used_mb ?? 0) / g.mem_total_mb) * 100 : 0} />
                      <div className="sub">
                        util {g.util_pct ?? '—'}% · {g.temp_c ?? '—'}°C · {g.power_w ?? '—'} W
                        {usage.process.vram_mb !== null ? ` · this process ${fmtMb(usage.process.vram_mb)}` : ''}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="panel">
                  <div className="panel-title">
                    <span>Resident Models</span>
                    <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--muted)' }}>
                      RAM/VRAM = measured delta at load · Duty = busy time in last 10 s
                    </span>
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table className="res-table">
                      <thead>
                        <tr>
                          <th>Kind</th>
                          <th>Model</th>
                          <th>Backend</th>
                          <th>Disk</th>
                          <th>RAM Δ</th>
                          <th>VRAM Δ</th>
                          <th>Threads</th>
                          <th>Load</th>
                          <th>Uptime</th>
                          <th>Ops</th>
                          <th>Last</th>
                          <th>Duty (10s)</th>
                          <th style={{ textAlign: 'right' }}>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(['stt', 'tts', 'vad', 'denoiser'] as const).map((k) => {
                          const m = usage?.models?.[k] ?? null;
                          const busy = modelBusy === k;
                          return (
                            <tr key={k} className={m ? '' : 'unloaded'}>
                              <td><span className={`chip ${m ? 'loaded' : ''}`}>{k.toUpperCase()}</span></td>
                              <td className="mono">{m ? m.filename : 'UNLOADED'}</td>
                              <td className="mono">{m?.active_backend ?? '—'}</td>
                              <td>{m ? fmtMb(m.size_mb) : '—'}</td>
                              <td>{m ? fmtMb(m.ram_mb) : '—'}</td>
                              <td>{m ? fmtMb(m.vram_mb) : '—'}</td>
                              <td>{m ? (m.threads ? m.threads : `auto (${m.threads_effective})`) : '—'}</td>
                              <td>{m ? `${m.load_ms} ms` : '—'}</td>
                              <td>{m ? fmtUptime(m.uptime_s) : '—'}</td>
                              <td>{m?.usage?.calls ?? '—'}</td>
                              <td>{m?.usage?.last_ms != null ? `${m.usage.last_ms} ms` : '—'}</td>
                              <td style={{ minWidth: 110 }}>
                                {m ? (
                                  <>
                                    <UsageBar pct={m.usage?.duty_pct} />
                                    <span className="sub">{m.usage?.duty_pct ?? 0}%</span>
                                  </>
                                ) : '—'}
                              </td>
                              <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                                {m ? (
                                  <>
                                    <button className="btn sm" disabled={busy} onClick={() => reloadModel(k)}>
                                      {busy ? '...' : 'Reload'}
                                    </button>{' '}
                                    <button className="btn sm danger" disabled={busy} onClick={() => unloadModel(k)}>
                                      Unload
                                    </button>
                                  </>
                                ) : (
                                  <button className="btn sm primary" disabled={busy} onClick={() => loadModel(k)}>
                                    {busy ? 'Loading...' : 'Load'}
                                  </button>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}

            {tab === 'models' && (
              <div className="panel">
                <div className="panel-title">
                  <span>Official Model Catalog &amp; Memory Manager (shared `data/models/`)</span>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    {(['all', 'stt', 'tts', 'vad', 'denoiser'] as const).map((f) => (
                      <button
                        key={f}
                        className={`btn sm ${catalogFilter === f ? 'primary' : ''}`}
                        onClick={() => setCatalogFilter(f)}
                      >
                        {f.toUpperCase()}
                      </button>
                    ))}
                    <input
                      type="text"
                      placeholder="Filter..."
                      style={{ width: 150 }}
                      value={catalogSearch}
                      onChange={(e) => setCatalogSearch(e.target.value)}
                    />
                    <button className="btn sm" onClick={() => void refreshInfo()}>Refresh</button>
                  </div>
                </div>
                <table className="bench">
                  <thead>
                    <tr>
                      <th>Kind</th>
                      <th>Model / Quant</th>
                      <th>Filename</th>
                      <th>Req VRAM / RAM</th>
                      <th>Disk Status</th>
                      <th>Memory State</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {info?.catalog
                      .filter((m) => (catalogFilter === 'all' || m.kind === catalogFilter))
                      .filter((m) => !catalogSearch.trim() || m.filename.toLowerCase().includes(catalogSearch.toLowerCase()))
                      .map((m) => {
                      const loaded = info.loaded_models?.[m.kind]?.filename === m.filename;
                      const dl = m.download_state;
                      return (
                        <tr key={m.filename}>
                          <td>{m.kind.toUpperCase()}</td>
                          <td>{m.name} ({m.quant})</td>
                          <td>{m.filename}</td>
                          <td>{m.min_vram_mb} / {m.min_ram_mb} MB</td>
                          <td>
                            {m.downloaded ? (
                              <span style={{ color: 'var(--ok)' }}>READY ({m.size_mb} MB)</span>
                            ) : dl?.status === 'downloading' ? (
                              <span style={{ color: 'var(--warn)' }}>DOWNLOADING {dl.pct}%</span>
                            ) : dl?.status === 'error' ? (
                              <span style={{ color: 'var(--err)' }}>ERR: {dl.error}</span>
                            ) : (
                              <span style={{ color: 'var(--muted)' }}>
                                MISSING{m.download_size_mb ? ` (${m.download_size_mb} MB)` : ''}
                              </span>
                            )}
                          </td>
                          <td>
                            {loaded ? (
                              <span style={{ color: '#93c5fd' }}>
                                LOADED ({info.loaded_models[m.kind]?.active_backend})
                              </span>
                            ) : (
                              <span style={{ color: 'var(--muted)' }}>—</span>
                            )}
                          </td>
                          <td style={{ display: 'flex', gap: 6 }}>
                            {!m.downloaded ? (
                              <button
                                className="btn sm primary"
                                disabled={dl?.status === 'downloading'}
                                onClick={() => void downloadModel(m)}
                              >
                                <Download size={12} /> Download
                              </button>
                            ) : (
                              <>
                                {loaded ? (
                                  <button className="btn sm danger" onClick={() => void unloadModel(m.kind)}>
                                    Unload
                                  </button>
                                ) : (
                                  <button
                                    className="btn sm ok"
                                    disabled={modelBusy === m.kind}
                                    onClick={() => void loadModel(m.kind, m.filename)}
                                  >
                                    Load
                                  </button>
                                )}
                                <button className="btn sm" onClick={() => void deleteModel(m)} title="Delete from disk">
                                  <Trash2 size={12} />
                                </button>
                              </>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </main>
        </div>

        {/* PERSISTENT RESIZABLE EXECUTION & TIMING LOG */}
        <div className="resizer-h" onMouseDown={startDragLog} title="Drag to resize log panel" />
        <footer className="bottom-log" style={{ height: logCollapsed ? 36 : logHeight }}>
          <div className="bottom-log-hdr">
            <span>EXECUTION &amp; TIMING LOG ({logs.length})</span>
            <div style={{ display: 'flex', gap: 6 }}>
              <button className="btn sm" onClick={() => setLogs([])}>Clear</button>
              <button className="btn sm" onClick={() => setLogCollapsed((c) => !c)}>
                {logCollapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              </button>
            </div>
          </div>
          {!logCollapsed && (
            <div className="bottom-log-body">
              {logs.length === 0 ? (
                <div style={{ color: 'var(--muted)' }}>No operations recorded yet.</div>
              ) : (
                logs.map((l, i) => (
                  <div key={i} className={l.level === 'ok' ? 'log-ok' : l.level === 'warn' ? 'log-warn' : l.level === 'err' ? 'log-err' : ''}>
                    [{l.ts}] {l.msg}
                  </div>
                ))
              )}
            </div>
          )}
        </footer>
      </div>
    </div>
  );
}
