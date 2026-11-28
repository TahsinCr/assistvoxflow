import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  Cpu,
  Download,
  Mic,
  Play,
  Radio,
  Sliders,
  Square,
  Upload,
  Volume2,
  Zap,
} from 'lucide-react';
import { BrowserMicStream, encodeWav16k } from './audioUtils';
import type { TabId, WorkbenchInfo } from './types';

function b64ToAudioUrl(b64: string): string {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
}

export default function App() {
  const [info, setInfo] = useState<WorkbenchInfo | null>(null);
  const [tab, setTab] = useState<TabId>('stt');
  const [statusMsg, setStatusMsg] = useState<string>('Ready');

  // Shared hardware & language
  const [backend, setBackend] = useState('auto');
  const [deviceIndex, setDeviceIndex] = useState(-1);
  const [threads, setThreads] = useState(0);
  const [language, setLanguage] = useState('auto');

  // STT params
  const [sttModel, setSttModel] = useState('auto');
  const [beamSize, setBeamSize] = useState(0);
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
  const [alignAttTail, setAlignAttTail] = useState(0);

  // STT state
  const [sttLiveMode, setSttLiveMode] = useState(false);
  const [sttRecording, setSttRecording] = useState(false);
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [sttBusy, setSttBusy] = useState(false);
  const [sttRes, setSttRes] = useState<any>(null);
  const [sttLivePartial, setSttLivePartial] = useState('');
  const [sttLiveFinal, setSttLiveFinal] = useState<string[]>([]);

  // TTS params
  const [ttsModel, setTtsModel] = useState('auto');
  const [ttsText, setTtsText] = useState('Merhaba, ben AssistVoxFlow. Gerçek zamanlı, çevrimdışı sesli asistan altyapısı.');
  const [ttsLang, setTtsLang] = useState('tr');
  const [ttsVoice, setTtsVoice] = useState('');
  const [ttsSteps, setTtsSteps] = useState(0);
  const [ttsSpeed, setTtsSpeed] = useState(0.0);
  const [ttsSeed, setTtsSeed] = useState(42);
  const [ttsChunkTokens, setTtsChunkTokens] = useState(300);
  const [ttsPrewarm, setTtsPrewarm] = useState(true);
  const [ttsStreaming, setTtsStreaming] = useState(false);
  const [ttsBusy, setTtsBusy] = useState(false);
  const [ttsRes, setTtsRes] = useState<any>(null);
  const [ttsAudioUrl, setTtsAudioUrl] = useState<string | null>(null);

  // Denoise & VAD params
  const [denFile, setDenFile] = useState<File | null>(null);
  const [addNoise, setAddNoise] = useState(0.35);
  const [denBusy, setDenBusy] = useState(false);
  const [denRes, setDenRes] = useState<any>(null);
  const [denInUrl, setDenInUrl] = useState<string | null>(null);
  const [denOutUrl, setDenOutUrl] = useState<string | null>(null);

  // VAD / AudioProc / Duplex params
  const [vadThreshold, setVadThreshold] = useState(0.5);
  const [minSpeechMs, setMinSpeechMs] = useState(250);
  const [minSilenceMs, setMinSilenceMs] = useState(100);
  const [speechPadMs, setSpeechPadMs] = useState(30);
  const [endSilenceMs, setEndSilenceMs] = useState(450);
  const [preRollMs, setPreRollMs] = useState(200);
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
  const [ttsActive, setTtsActive] = useState(false);
  const [micRms, setMicRms] = useState(0);
  const [duplexSpeakText, setDuplexSpeakText] = useState(
    'Hello, I am speaking continuously via Supertonic 3 so you can test acoustic echo cancellation and barge-in interruption strategies.',
  );
  const [duplexEvents, setDuplexEvents] = useState<string[]>([]);
  const [bargeBenchBusy, setBargeBenchBusy] = useState(false);
  const [bargeBenchRows, setBargeBenchRows] = useState<any[]>([]);

  const micRef = useRef<BrowserMicStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    fetch('/api/info')
      .then((r) => r.json())
      .then((d: WorkbenchInfo) => {
        setInfo(d);
        if (d.models.stt.length > 0) setSttModel(d.models.stt[0].filename);
        if (d.models.tts.length > 0) setTtsModel(d.models.tts[0].filename);
      })
      .catch((e) => setStatusMsg(`Backend error: ${e}`));
  }, []);

  const pushLog = (line: string) => {
    const ts = new Date().toLocaleTimeString('en-GB', { hour12: false });
    setDuplexEvents((prev) => [`[${ts}] ${line}`, ...prev.slice(0, 120)]);
  };

  // --- Normal STT ---
  const runNormalStt = async (blobOrFile: Blob | File, filename = 'recording.wav') => {
    setSttBusy(true);
    setStatusMsg('Transcribing...');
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
      const r = await fetch('/api/stt', { method: 'POST', body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'STT failed');
      setSttRes(data);
      setStatusMsg(`STT done in ${data.wall_ms} ms (RTF ${data.rtf})`);
    } catch (e: any) {
      setStatusMsg(`Error: ${e.message}`);
    } finally {
      setSttBusy(false);
    }
  };

  const toggleSttRecord = async () => {
    if (sttRecording) {
      setSttRecording(false);
      if (sttLiveMode) {
        micRef.current?.stop();
        wsRef.current?.send(JSON.stringify({ cmd: 'stop' }));
        wsRef.current?.close();
        wsRef.current = null;
        setStatusMsg('Live STT stopped');
      } else {
        const pcm = micRef.current?.stop() ?? new Float32Array(0);
        setMicRms(0);
        if (pcm.length > 0) {
          await runNormalStt(encodeWav16k(pcm, 16000), 'mic_capture.wav');
        }
      }
      return;
    }

    if (sttLiveMode) {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${location.host}/ws/duplex`);
      wsRef.current = ws;
      setSttLivePartial('');
      setSttLiveFinal([]);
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
            align_att_tail_frames: alignAttTail,
            denoise_mode: sttDenoise ? 'stt_only' : 'off',
            beam_size: beamSize,
            temperature,
            initial_prompt: initialPrompt,
            flash_attn: flashAttn,
            vad_threshold: vadThreshold,
            end_silence_ms: endSilenceMs,
          },
        }));
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'partial') setSttLivePartial(msg.text || '');
        else if (msg.type === 'utterance') {
          setSttLivePartial('');
          if (msg.text) setSttLiveFinal((prev) => [...prev, msg.text]);
        } else if (msg.type === 'speech_state') {
          setIsSpeaking(!!msg.speaking);
        }
      };
      const mic = new BrowserMicStream();
      micRef.current = mic;
      await mic.start((chunk, rms) => {
        setMicRms(rms);
        if (ws.readyState === WebSocket.OPEN) ws.send(chunk.buffer);
      });
      setSttRecording(true);
      setStatusMsg('Live STT streaming...');
    } else {
      const mic = new BrowserMicStream();
      micRef.current = mic;
      await mic.start((_c, rms) => setMicRms(rms));
      setSttRecording(true);
      setStatusMsg('Recording (Normal STT)...');
    }
  };

  // --- TTS ---
  const runTts = async () => {
    setTtsBusy(true);
    setStatusMsg('Synthesizing TTS...');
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
          prewarm: ttsPrewarm,
          backend,
          device_index: deviceIndex,
          threads,
          streaming_mode: ttsStreaming,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'TTS failed');
      setTtsRes(data);
      if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
      setTtsAudioUrl(b64ToAudioUrl(data.wav_base64));
      setStatusMsg(`TTS ready in ${data.wall_ms} ms (RTF ${data.rtf})`);
    } catch (e: any) {
      setStatusMsg(`Error: ${e.message}`);
    } finally {
      setTtsBusy(false);
    }
  };

  // --- Denoise ---
  const runDenoise = async () => {
    if (!denFile) return;
    setDenBusy(true);
    setStatusMsg('Running GTCRN Denoiser...');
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
      setStatusMsg(`GTCRN finished in ${data.wall_ms} ms (RTF ${data.rtf})`);
    } catch (e: any) {
      setStatusMsg(`Error: ${e.message}`);
    } finally {
      setDenBusy(false);
    }
  };

  // --- Duplex & Barge-in ---
  const startDuplex = async () => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/duplex`);
    wsRef.current = ws;
    setDuplexEvents([]);
    setSttLivePartial('');
    setSttLiveFinal([]);

    ws.onopen = async () => {
      ws.send(JSON.stringify({
        cmd: 'start',
        config: {
          duplex_mode: duplexMode,
          llm_url: llmUrl,
          audio_io: audioSource === 'native',
          stt_model: sttModel,
          tts_model: ttsModel,
          language,
          backend,
          stt_stream_mode: sttStreamMode,
          step_ms: stepMs,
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
        });
      }
      setDuplexRunning(true);
      setStatusMsg(`Duplex session running (${duplexMode} / ${audioSource})`);
      pushLog(`START mode=${duplexMode} audio=${audioSource} barge_in=${bargeStrategy}`);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'speech_state') {
        setIsSpeaking(!!msg.speaking);
        pushLog(`VAD speaking=${msg.speaking} tts_active=${msg.tts_active}`);
      } else if (msg.type === 'partial') {
        setSttLivePartial(msg.text || '');
      } else if (msg.type === 'utterance') {
        setSttLivePartial('');
        if (msg.text) {
          setSttLiveFinal((prev) => [...prev, msg.text]);
          pushLog(`UTTERANCE (${msg.language}): "${msg.text}"`);
        }
      } else if (msg.type === 'tts_start') {
        setTtsActive(true);
        pushLog(`TTS_START: "${msg.text}"`);
      } else if (msg.type === 'tts_end') {
        setTtsActive(false);
        pushLog(`TTS_END (${msg.wall_ms} ms)`);
      } else if (msg.type === 'barge_in') {
        pushLog(`BARGE_IN (${msg.source})`);
      } else if (msg.type === 'llm_reply') {
        pushLog(`LLM_REPLY: "${msg.text}"`);
      } else if (msg.type === 'error') {
        pushLog(`ERROR: ${msg.message}`);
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
    setStatusMsg('Duplex session stopped');
  };

  const runBargeBench = async () => {
    setBargeBenchBusy(true);
    setStatusMsg('Running deterministic A/B barge-in strategy benchmark...');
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
      setStatusMsg('Barge-in strategy A/B benchmark finished');
    } catch (e: any) {
      setStatusMsg(`Error: ${e.message}`);
    } finally {
      setBargeBenchBusy(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <span>AssistVoxFlow</span>
          <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: 12 }}>Workbench</span>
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
          <button className={`tab-btn ${tab === 'duplex' ? 'active' : ''}`} onClick={() => setTab('duplex')}>
            <Radio size={14} /> Duplex &amp; Barge-in
          </button>
        </nav>

        <div className="hw-strip">
          {info?.compute_devices.map((d) => (
            <span key={d.index} className={`chip ${d.type === 'gpu' ? 'gpu' : ''}`}>
              {d.name} ({d.type})
            </span>
          ))}
        </div>
      </header>

      <div className="workspace">
        {/* LEFT INSPECTOR */}
        <aside className="inspector">
          <div className="section">
            <div className="section-hdr">
              <span><Cpu size={12} style={{ verticalAlign: -2, marginRight: 5 }} />Compute &amp; Backend</span>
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
                <span><Sliders size={12} style={{ verticalAlign: -2, marginRight: 5 }} />Whisper STT Tuning</span>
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
                  <label>Beam Size (0=greedy)</label>
                  <input type="number" min={0} max={10} value={beamSize} onChange={(e) => setBeamSize(Number(e.target.value))} />
                </div>
              </div>
              <div className="row-2">
                <div className="field">
                  <label>Temperature <span className="val">{temperature.toFixed(2)}</span></label>
                  <input type="range" min={0} max={1} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Step ms (0=auto)</label>
                  <input type="number" min={0} step={50} value={stepMs} onChange={(e) => setStepMs(Number(e.target.value))} />
                </div>
              </div>
              <div className="field">
                <label>Initial Prompt (Vocab hint)</label>
                <input type="text" placeholder="Optional domain terms..." value={initialPrompt} onChange={(e) => setInitialPrompt(e.target.value)} />
              </div>
              <div className="field">
                <label>AlignAtt Tail Frames (0=auto)</label>
                <input type="number" min={0} max={100} value={alignAttTail} onChange={(e) => setAlignAttTail(Number(e.target.value))} />
              </div>
              <div className="check-row"><span>Flash Attention</span><input type="checkbox" checked={flashAttn} onChange={(e) => setFlashAttn(e.target.checked)} /></div>
              <div className="check-row"><span>Suppress Blank</span><input type="checkbox" checked={suppressBlank} onChange={(e) => setSuppressBlank(e.target.checked)} /></div>
              <div className="check-row"><span>Translate to EN</span><input type="checkbox" checked={translate} onChange={(e) => setTranslate(e.target.checked)} /></div>
              <div className="check-row"><span>No Timestamps (faster)</span><input type="checkbox" checked={noTimestamps} onChange={(e) => setNoTimestamps(e.target.checked)} /></div>
            </div>
          )}

          {(tab === 'tts' || tab === 'duplex') && (
            <div className="section">
              <div className="section-hdr">
                <span><Volume2 size={12} style={{ verticalAlign: -2, marginRight: 5 }} />Supertonic 3 TTS Quality</span>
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
                  <label>TTS Language</label>
                  <select value={ttsLang} onChange={(e) => setTtsLang(e.target.value)}>
                    <option value="tr">tr</option>
                    <option value="en">en</option>
                    <option value="de">de</option>
                    <option value="fr">fr</option>
                    <option value="es">es</option>
                    <option value="ja">ja</option>
                    <option value="ko">ko</option>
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
                  <label>Diffusion Steps (0=default)</label>
                  <input type="number" min={0} max={32} value={ttsSteps} onChange={(e) => setTtsSteps(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Speed (0=default) <span className="val">{ttsSpeed.toFixed(2)}</span></label>
                  <input type="range" min={0} max={2} step={0.05} value={ttsSpeed} onChange={(e) => setTtsSpeed(Number(e.target.value))} />
                </div>
              </div>
              <div className="row-2">
                <div className="field">
                  <label>Seed</label>
                  <input type="number" value={ttsSeed} onChange={(e) => setTtsSeed(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Chunk Tokens</label>
                  <input type="number" min={0} step={50} value={ttsChunkTokens} onChange={(e) => setTtsChunkTokens(Number(e.target.value))} />
                </div>
              </div>
              <div className="check-row"><span>Prewarm Shader/Graph</span><input type="checkbox" checked={ttsPrewarm} onChange={(e) => setTtsPrewarm(e.target.checked)} /></div>
            </div>
          )}

          {(tab === 'denoise' || tab === 'duplex') && (
            <div className="section">
              <div className="section-hdr">
                <span><Activity size={12} style={{ verticalAlign: -2, marginRight: 5 }} />VAD, GTCRN &amp; WebRTC AP</span>
              </div>
              <div className="field">
                <label>VAD Threshold <span className="val">{vadThreshold.toFixed(2)}</span></label>
                <input type="range" min={0.1} max={0.95} step={0.05} value={vadThreshold} onChange={(e) => setVadThreshold(Number(e.target.value))} />
              </div>
              <div className="row-2">
                <div className="field">
                  <label>End Silence (ms)</label>
                  <input type="number" min={100} step={50} value={endSilenceMs} onChange={(e) => setEndSilenceMs(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Pre-roll (ms)</label>
                  <input type="number" min={0} step={50} value={preRollMs} onChange={(e) => setPreRollMs(Number(e.target.value))} />
                </div>
              </div>
              <div className="row-2">
                <div className="field">
                  <label>Min Speech (ms)</label>
                  <input type="number" min={50} step={25} value={minSpeechMs} onChange={(e) => setMinSpeechMs(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Min Silence (ms)</label>
                  <input type="number" min={25} step={25} value={minSilenceMs} onChange={(e) => setMinSilenceMs(Number(e.target.value))} />
                </div>
              </div>
              <div className="field">
                <label>GTCRN Denoise Mode</label>
                <select value={denoiseMode} onChange={(e) => setDenoiseMode(e.target.value)}>
                  {(info?.options.denoise_modes || ['off', 'vad_only', 'stt_only', 'full']).map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>
              <div className="check-row"><span>WebRTC AEC3 (Echo Cancel)</span><input type="checkbox" checked={aec3} onChange={(e) => setAec3(e.target.checked)} /></div>
              <div className="check-row"><span>WebRTC AGC2 (Gain Control)</span><input type="checkbox" checked={agc2} onChange={(e) => setAgc2(e.target.checked)} /></div>
              <div className="check-row"><span>High-Pass Filter (&lt;80Hz)</span><input type="checkbox" checked={hpf} onChange={(e) => setHpf(e.target.checked)} /></div>
              <div className="row-2" style={{ marginTop: 6 }}>
                <div className="field">
                  <label>Stream Delay (ms)</label>
                  <input type="number" min={0} step={10} value={streamDelayMs} onChange={(e) => setStreamDelayMs(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>AGC2 Fixed dB</label>
                  <input type="number" min={0} step={1} value={agc2FixedGain} onChange={(e) => setAgc2FixedGain(Number(e.target.value))} />
                </div>
              </div>
              <div className="row-2">
                <div className="field">
                  <label>Headroom (dB)</label>
                  <input type="number" min={0} step={1} value={agc2Headroom} onChange={(e) => setAgc2Headroom(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>Max Gain (dB)</label>
                  <input type="number" min={0} step={2} value={agc2MaxGain} onChange={(e) => setAgc2MaxGain(Number(e.target.value))} />
                </div>
              </div>
              <div className="field" style={{ marginTop: 6 }}>
                <label>Speech Pad (ms)</label>
                <input type="number" min={0} step={10} value={speechPadMs} onChange={(e) => setSpeechPadMs(Number(e.target.value))} />
              </div>
            </div>
          )}
        </aside>

        {/* MAIN STAGE */}
        <main className="stage">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontFamily: 'var(--mono)', fontSize: 11.5, color: 'var(--muted)' }}>
              STATUS: <span style={{ color: 'var(--text)' }}>{statusMsg}</span>
            </span>
            <span className={`vad-pill ${isSpeaking ? 'speaking' : ttsActive ? 'tts' : ''}`}>
              {isSpeaking ? 'VAD: SPEECH' : ttsActive ? 'TTS: SPEAKING' : 'IDLE'}
              {micRms > 0 && ` | RMS ${micRms.toFixed(3)}`}
            </span>
          </div>

          {tab === 'stt' && (
            <>
              <div className="panel">
                <div className="panel-title">
                  <span>Speech-to-Text (Normal &amp; Live Streaming)</span>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 400 }}>
                    <input type="checkbox" checked={sttLiveMode} onChange={(e) => setSttLiveMode(e.target.checked)} disabled={sttRecording} />
                    Live Streaming Mode
                  </label>
                </div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                  <button className={`btn ${sttRecording ? 'danger' : 'primary'}`} onClick={toggleSttRecord} disabled={sttBusy}>
                    {sttRecording ? <><Square size={13} /> Stop Mic</> : <><Mic size={13} /> {sttLiveMode ? 'Start Live Mic' : 'Record Mic (Normal)'}</>}
                  </button>
                  <label className="btn" style={{ cursor: 'pointer' }}>
                    <Upload size={13} /> {sttFile ? sttFile.name : 'Choose WAV File'}
                    <input type="file" accept=".wav,audio/wav" hidden onChange={(e) => setSttFile(e.target.files?.[0] || null)} />
                  </label>
                  <button className="btn ok" disabled={!sttFile || sttBusy || sttRecording} onClick={() => sttFile && runNormalStt(sttFile, sttFile.name)}>
                    <Play size={13} /> Transcribe File
                  </button>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: '#a1a1aa' }}>
                    <input type="checkbox" checked={sttUseVad} onChange={(e) => setSttUseVad(e.target.checked)} /> Silero VAD
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: '#a1a1aa' }}>
                    <input type="checkbox" checked={sttDenoise} onChange={(e) => setSttDenoise(e.target.checked)} /> GTCRN Denoise
                  </label>
                </div>
              </div>

              {sttRes && !sttLiveMode && (
                <div className="metrics-grid">
                  <div className="metric-card"><div className="k">Backend</div><div className="v" style={{ fontSize: 12 }}>{sttRes.active_backend}</div></div>
                  <div className="metric-card"><div className="k">Audio</div><div className="v">{sttRes.audio_sec} s</div></div>
                  <div className="metric-card"><div className="k">Latency</div><div className="v">{sttRes.wall_ms} ms</div></div>
                  <div className="metric-card"><div className="k">RTF</div><div className="v">{sttRes.rtf}</div></div>
                  <div className="metric-card"><div className="k">Language</div><div className="v">{sttRes.detected_language}</div></div>
                </div>
              )}

              <div className="panel">
                <div className="panel-title"><span>Transcript Output</span></div>
                <div className="transcript-box">
                  {sttLiveMode ? (
                    <>
                      {sttLiveFinal.map((line, i) => <div key={i}>{line}</div>)}
                      {sttLivePartial && <div className="partial-line">{sttLivePartial}</div>}
                      {sttLiveFinal.length === 0 && !sttLivePartial && <span style={{ color: 'var(--muted)' }}>Start Live Mic to see partial and final transcripts...</span>}
                    </>
                  ) : (
                    sttRes?.text || <span style={{ color: 'var(--muted)' }}>Record audio or upload a WAV file to transcribe.</span>
                  )}
                </div>
              </div>
            </>
          )}

          {tab === 'tts' && (
            <>
              <div className="panel">
                <div className="panel-title">
                  <span>Supertonic 3 Text-to-Speech</span>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 400 }}>
                    <input type="checkbox" checked={ttsStreaming} onChange={(e) => setTtsStreaming(e.target.checked)} />
                    Chunked Stream Mode (TTFA)
                  </label>
                </div>
                <textarea value={ttsText} onChange={(e) => setTtsText(e.target.value)} />
                <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
                  <button className="btn primary" onClick={runTts} disabled={ttsBusy || !ttsText.trim()}>
                    <Play size={13} /> {ttsBusy ? 'Synthesizing...' : 'Synthesize Speech'}
                  </button>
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
                  <div className="metric-card"><div className="k">Audio</div><div className="v">{ttsRes.audio_sec} s @ {ttsRes.sample_rate}Hz</div></div>
                  <div className="metric-card"><div className="k">Wall Time</div><div className="v">{ttsRes.wall_ms} ms</div></div>
                  <div className="metric-card"><div className="k">TTFA</div><div className="v">{ttsRes.ttfa_ms} ms</div></div>
                  <div className="metric-card"><div className="k">RTF</div><div className="v">{ttsRes.rtf}</div></div>
                  <div className="metric-card"><div className="k">Chunks</div><div className="v">{ttsRes.chunks}</div></div>
                </div>
              )}

              {ttsAudioUrl && (
                <div className="panel">
                  <div className="panel-title"><span>Synthesized Audio Playback</span></div>
                  <audio controls src={ttsAudioUrl} />
                </div>
              )}
            </>
          )}

          {tab === 'denoise' && (
            <>
              <div className="panel">
                <div className="panel-title"><span>GTCRN Neural Denoiser A/B Tester</span></div>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                  <label className="btn" style={{ cursor: 'pointer' }}>
                    <Upload size={13} /> {denFile ? denFile.name : 'Choose WAV File'}
                    <input type="file" accept=".wav,audio/wav" hidden onChange={(e) => setDenFile(e.target.files?.[0] || null)} />
                  </label>
                  <div style={{ width: 220 }}>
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

          {tab === 'duplex' && (
            <>
              <div className="panel">
                <div className="panel-title">
                  <span>Full-Duplex Live Session &amp; Barge-in Strategy</span>
                  <div style={{ display: 'flex', gap: 8 }}>
                    {!duplexRunning ? (
                      <button className="btn primary" onClick={startDuplex}><Radio size={13} /> Start Duplex Session</button>
                    ) : (
                      <button className="btn danger" onClick={stopDuplex}><Square size={13} /> Stop Session</button>
                    )}
                  </div>
                </div>

                <div className="row-2" style={{ marginBottom: 10 }}>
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

                {duplexMode === 'llm' && (
                  <div className="field" style={{ marginBottom: 10 }}>
                    <label>OpenAI-compatible Local LLM URL</label>
                    <input type="text" value={llmUrl} onChange={(e) => setLlmUrl(e.target.value)} disabled={duplexRunning} />
                  </div>
                )}

                <div className="row-2" style={{ marginBottom: 10 }}>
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
                  <button
                    className="btn ok"
                    disabled={!duplexRunning}
                    onClick={() => wsRef.current?.send(JSON.stringify({ cmd: 'speak', text: duplexSpeakText }))}
                  >
                    <Volume2 size={13} /> Speak
                  </button>
                  <button
                    className="btn danger"
                    disabled={!duplexRunning}
                    onClick={() => wsRef.current?.send(JSON.stringify({ cmd: 'interrupt' }))}
                  >
                    Interrupt
                  </button>
                </div>
              </div>

              <div className="row-2">
                <div className="panel">
                  <div className="panel-title"><span>Live Transcript Stream</span></div>
                  <div className="transcript-box" style={{ minHeight: 160 }}>
                    {sttLiveFinal.map((t, i) => <div key={i}>{t}</div>)}
                    {sttLivePartial && <div className="partial-line">{sttLivePartial}</div>}
                    {sttLiveFinal.length === 0 && !sttLivePartial && <span style={{ color: 'var(--muted)' }}>Waiting for speech...</span>}
                  </div>
                </div>
                <div className="panel">
                  <div className="panel-title"><span>Real-Time Event Telemetry</span></div>
                  <div className="log-box">
                    {duplexEvents.map((l, i) => <div key={i}>{l}</div>)}
                  </div>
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
                        <th>64 ms Blip False Trigger</th>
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
        </main>
      </div>
    </div>
  );
}
