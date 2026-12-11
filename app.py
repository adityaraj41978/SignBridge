from collections import deque
import os
import signal
import threading
import time
from types import SimpleNamespace
import webbrowser
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from isl_grammar import format_isl_sentence
from realtime_signbridge_v8 import (
    MODEL_PATH, CLASS_MAP_PATH, PROTO_PATH, HAND_TASK_PATH, POSE_TASK_PATH,
    WINDOW_SIZE, MIN_WINDOW_FRAMES, PREDICT_EVERY_N_FRAMES, CONSENSUS_COUNT,
    COOLDOWN_SECONDS, END_SILENCE_SECONDS,
    load_id_to_class, load_prototypes, extract_frame_45,
    resample_window_30, has_enough_motion, run_inference
)

app = FastAPI(title="SignBridge Cloud")

# --- Load V8 Keras Model Once at Startup ---
id_to_class = load_id_to_class(CLASS_MAP_PATH)
vocab_list = sorted(id_to_class.values())
base_model = tf.keras.models.load_model(MODEL_PATH)
dense_layers = [l for l in base_model.layers if isinstance(l, tf.keras.layers.Dense)]
dual_model = tf.keras.Model(inputs=base_model.inputs, outputs=[base_model.output, dense_layers[-2].output])
_ = dual_model(np.zeros((1, 30, 96), dtype=np.float32), training=False)
protos = load_prototypes(PROTO_PATH)
calibrated_list = list(protos.keys())

# --- Per-Visitor Session Management ---
sessions_lock = threading.Lock()
sessions: dict[str, dict] = {}


def get_session(sid: str) -> dict:
    with sessions_lock:
        now = time.time()
        stale = [k for k, v in sessions.items() if now - v["last_seen"] > 900]
        for k in stale:
            del sessions[k]

        if sid not in sessions:
            sessions[sid] = {
                "lock": threading.Lock(),
                "window_buf": deque(maxlen=WINDOW_SIZE),
                "vote_history": deque(maxlen=CONSENSUS_COUNT),
                "frame_counter": 0,
                "last_hand_time": 0.0,
                "cooldown_until": 0.0,
                "ema_pose": None,
                "last_seen": now,
                "state": {
                    "status": "READY",
                    "framing": "SHOW SHOULDERS",
                    "candidate": "Raise hand(s) and sign...",
                    "glosses": [],
                    "english": "",
                    "history": [],
                    "last_confirmed": "",
                    "event_id": 0,
                    "vocab_count": len(id_to_class),
                    "calibrated": calibrated_list,
                },
            }
        sessions[sid]["last_seen"] = now
        return sessions[sid]


def to_mp_results(payload: dict):
    hands_raw = payload.get("hands") or []
    handed_raw = payload.get("handedness") or []
    pose_raw = payload.get("pose")

    h_landmarks = [[SimpleNamespace(x=pt[0], y=pt[1], z=pt[2]) for pt in hand] for hand in hands_raw]
    h_handedness = [[SimpleNamespace(category_name=label)] for label in handed_raw]
    h_res = SimpleNamespace(hand_landmarks=h_landmarks, handedness=h_handedness)

    p_landmarks = [[SimpleNamespace(x=pt[0], y=pt[1], z=pt[2]) for pt in pose_raw]] if pose_raw else []
    p_res = SimpleNamespace(pose_landmarks=p_landmarks)
    return h_res, p_res


@app.get("/models/hand_landmarker.task")
def serve_hand_model():
    return FileResponse(HAND_TASK_PATH, media_type="application/octet-stream")


@app.get("/models/pose_landmarker_full.task")
def serve_pose_model():
    return FileResponse(POSE_TASK_PATH, media_type="application/octet-stream")


@app.post("/api/landmarks")
async def process_landmarks(request: Request, sid: str = "default"):
    payload = await request.json()
    h_res, p_res = to_mp_results(payload)

    sess = get_session(sid)
    with sess["lock"]:
        frame_arr, hand_in_zone, sh_width, ema_pose = extract_frame_45(h_res, p_res, sess["ema_pose"])
        sess["ema_pose"] = ema_pose

        now = time.time()
        confirmed_word = None
        cand_label = None
        window_buf = sess["window_buf"]
        vote_history = sess["vote_history"]

        if hand_in_zone:
            sess["last_hand_time"] = now
            window_buf.append(frame_arr)
            sess["frame_counter"] += 1

            if now >= sess["cooldown_until"] and len(window_buf) >= MIN_WINDOW_FRAMES and (sess["frame_counter"] % PREDICT_EVERY_N_FRAMES == 0):
                seq_raw = resample_window_30(list(window_buf))
                if seq_raw is not None and has_enough_motion(seq_raw):
                    cand, _, cand_label = run_inference(dual_model, seq_raw, id_to_class, protos)
                    if cand:
                        vote_history.append(cand)
                        if len(vote_history) == CONSENSUS_COUNT and len(set(vote_history)) == 1:
                            confirmed_word = cand
                    else:
                        vote_history.clear()
        elif len(window_buf) > 0:
            if now >= sess["cooldown_until"] and (now - sess["last_hand_time"]) >= END_SILENCE_SECONDS:
                seq_raw = resample_window_30(list(window_buf))
                if seq_raw is not None and has_enough_motion(seq_raw):
                    cand, _, cand_label = run_inference(dual_model, seq_raw, id_to_class, protos)
                    if cand:
                        confirmed_word = cand
                window_buf.clear()
                vote_history.clear()

        framing_msg = "FRAMING OK" if 0.12 <= sh_width <= 0.48 else ("SIT BACK SLIGHTLY" if sh_width > 0.48 else "SHOW SHOULDERS")
        status_str = "COOLDOWN" if now < sess["cooldown_until"] else ("LISTENING" if hand_in_zone else "READY")

        st = sess["state"]
        st["status"] = status_str
        st["framing"] = framing_msg
        if cand_label:
            st["candidate"] = cand_label
        if confirmed_word:
            st["glosses"].append(confirmed_word)
            st["english"] = format_isl_sentence(st["glosses"])
            st["last_confirmed"] = confirmed_word
            st["event_id"] += 1
            st["candidate"] = f"Confirmed: {confirmed_word.upper()}"
            window_buf.clear()
            vote_history.clear()
            sess["cooldown_until"] = now + COOLDOWN_SECONDS

        return JSONResponse(st)


@app.get("/api/vocab")
def get_vocab():
    return JSONResponse({"words": vocab_list})


@app.post("/api/action/{cmd}")
def handle_action(cmd: str, sid: str = "default"):
    sess = get_session(sid)
    with sess["lock"]:
        st = sess["state"]
        if cmd == "undo" and st["glosses"]:
            st["glosses"].pop()
            st["english"] = format_isl_sentence(st["glosses"])
            st["candidate"] = "Removed last word."
        elif cmd == "clear":
            st["glosses"].clear()
            st["english"] = ""
            st["candidate"] = "Cleared."
        elif cmd == "speak_refresh":
            spoken = st["english"]
            if spoken:
                st["history"] = ([spoken] + st["history"])[:8]
            st["glosses"].clear()
            st["english"] = ""
            st["candidate"] = f"Spoke: {spoken}" if spoken else "Nothing to speak."
            return JSONResponse({"spoken": spoken, **st})
        return JSONResponse(st)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>SignBridge — Real-Time ISL Studio</title>
  <style>
    :root {
      --bg: #070b14;
      --bg-grad: radial-gradient(1200px 600px at 15% -10%, rgba(56, 189, 248, 0.14), transparent 60%),
                 radial-gradient(900px 500px at 90% 0%, rgba(99, 102, 241, 0.14), transparent 55%),
                 #070b14;
      --surface: rgba(15, 23, 42, 0.78);
      --surface-solid: #0f172a;
      --surface-2: rgba(2, 6, 23, 0.65);
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.26);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --gold: #fde047;
      --green: #4ade80;
      --warn: #fb923c;
      --danger: #f87171;
      --radius-lg: 20px;
      --radius-md: 14px;
    }

    * {
      box-sizing: border-box;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      -webkit-tap-highlight-color: transparent;
    }

    body {
      margin: 0;
      background: var(--bg-grad);
      color: var(--text);
      min-height: 100dvh;
      padding: 20px;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    header {
      width: 100%; max-width: 1240px; display: flex; justify-content: space-between;
      align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px;
    }

    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 40px; height: 40px; border-radius: 12px;
      background: linear-gradient(135deg, #38bdf8 0%, #6366f1 100%);
      display: grid; place-items: center; font-weight: 800; font-size: 0.95rem;
      color: #060b16; box-shadow: 0 8px 24px rgba(56, 189, 248, 0.28);
    }

    .brand-text h1 {
      margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.025em;
      display: flex; align-items: center; gap: 8px;
    }

    .brand-tag {
      font-size: 0.72rem; font-weight: 600; padding: 3px 8px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.12); color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.28); letter-spacing: 0.03em;
    }

    .brand-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .header-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

    .conn-badge {
      display: inline-flex; align-items: center; gap: 8px;
      background: var(--surface); border: 1px solid var(--border);
      padding: 8px 13px; border-radius: 999px; font-size: 0.8rem; color: #cbd5e1;
      backdrop-filter: blur(12px);
    }

    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
    .dot.offline { background: var(--danger); box-shadow: 0 0 10px var(--danger); }

    .workspace {
      width: 100%; max-width: 1240px; display: grid;
      grid-template-columns: 1.3fr 1fr; gap: 20px; align-items: stretch;
    }

    .panel {
      background: var(--surface); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 18px;
      display: flex; flex-direction: column; gap: 16px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    }

    .video-stage {
      position: relative; border-radius: 16px; overflow: hidden; background: #020617;
      aspect-ratio: 16 / 10; border: 1.5px solid var(--border-strong);
      transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }

    .video-stage.is-listening {
      border-color: rgba(56, 189, 248, 0.7);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.14), 0 12px 32px rgba(56, 189, 248, 0.18);
    }
    .video-stage.is-ready { border-color: rgba(74, 222, 128, 0.45); }
    .video-stage.is-cooldown { border-color: rgba(251, 146, 60, 0.6); }

    .video-stage video,
    .video-stage canvas.overlay-canvas {
      position: absolute; inset: 0; width: 100%; height: 100%;
      object-fit: cover; display: block; transform: scaleX(-1);
    }
    .video-stage canvas.overlay-canvas { pointer-events: none; z-index: 2; }

    .cam-prompt {
      position: absolute; inset: 0; display: grid; place-items: center;
      background: rgba(2, 6, 23, 0.88); text-align: center; padding: 20px; z-index: 5;
    }

    .hud-top {
      position: absolute; top: 12px; left: 12px; right: 12px;
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
      pointer-events: none; z-index: 4;
    }

    .hud-pill {
      display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px;
      border-radius: 999px; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.05em;
      background: rgba(2, 6, 23, 0.74); backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.14); color: var(--text);
    }

    .hud-pill.ok { color: var(--green); border-color: rgba(74, 222, 128, 0.35); }
    .hud-pill.warn { color: var(--warn); border-color: rgba(251, 146, 60, 0.4); }
    .hud-pill.listen { color: var(--accent); border-color: rgba(56, 189, 248, 0.45); }

    .pulse-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
    .hud-pill.listen .pulse-dot { animation: pulse 1.1s infinite ease-in-out; }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.35; transform: scale(1.45); }
    }

    .cand-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      background: var(--surface-2); border: 1px solid var(--border);
      border-radius: var(--radius-md); padding: 12px 14px;
    }

    .cand-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 2px; }
    .cand-value { font-size: 0.98rem; font-weight: 600; color: #e2e8f0; }

    .kbd-hints { display: flex; gap: 6px; flex-wrap: wrap; }
    .kbd {
      font-size: 0.72rem; color: var(--muted); background: rgba(15, 23, 42, 0.9);
      border: 1px solid var(--border); padding: 3px 7px; border-radius: 6px;
    }

    .section-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
    .section-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); }

    .english-card {
      background: linear-gradient(180deg, rgba(2, 6, 23, 0.85), rgba(15, 23, 42, 0.85));
      border: 1px solid var(--border-strong); border-radius: var(--radius-md); padding: 16px;
      min-height: 108px; display: flex; flex-direction: column; justify-content: center;
      transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .english-card.flash { border-color: rgba(253, 224, 71, 0.6); box-shadow: 0 0 24px rgba(253, 224, 71, 0.14); }
    .english-text { font-size: 1.45rem; font-weight: 700; line-height: 1.38; color: var(--gold); word-break: break-word; }
    .english-text.placeholder { color: #64748b; font-weight: 500; font-size: 1.05rem; }

    .gloss-strip {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-md);
      padding: 10px 12px; min-height: 48px; display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
    }
    .gloss-chip {
      background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3);
      color: #e0f2fe; padding: 4px 10px; border-radius: 8px; font-size: 0.84rem; font-weight: 600;
      animation: popIn 0.18s ease-out;
    }
    @keyframes popIn { from { opacity: 0; transform: translateY(4px) scale(0.95); } to { opacity: 1; transform: translateY(0) scale(1); } }
    .gloss-empty { color: #64748b; font-size: 0.86rem; }

    .speech-bar {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-md);
      padding: 10px 12px; display: flex; flex-direction: column; gap: 10px;
    }
    .speech-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .switch-wrap { display: inline-flex; align-items: center; gap: 9px; cursor: pointer; font-size: 0.85rem; font-weight: 500; color: #e2e8f0; }
    .switch { position: relative; width: 40px; height: 22px; }
    .switch input { opacity: 0; width: 0; height: 0; }
    .slider { position: absolute; inset: 0; background: #1e293b; border: 1px solid var(--border-strong); border-radius: 999px; transition: 0.2s; }
    .slider::before { content: ""; position: absolute; width: 16px; height: 16px; left: 2px; top: 2px; background: #cbd5e1; border-radius: 50%; transition: 0.2s; }
    .switch input:checked + .slider { background: rgba(56, 189, 248, 0.28); border-color: var(--accent); }
    .switch input:checked + .slider::before { transform: translateX(18px); background: var(--accent); }

    .voice-controls { display: grid; grid-template-columns: 1fr auto; gap: 8px; align-items: center; }
    select, input[type="range"] {
      background: #0b1120; color: #e2e8f0; border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 8px; font-size: 0.8rem; outline: none;
    }
    .rate-box { display: flex; align-items: center; gap: 6px; font-size: 0.78rem; color: var(--muted); }
    .rate-box input[type="range"] { width: 72px; padding: 0; }

    button {
      border: 1px solid transparent; border-radius: 12px; padding: 12px 14px;
      font-size: 0.9rem; font-weight: 600; cursor: pointer;
      transition: transform 0.1s ease, background 0.18s ease, border-color 0.18s ease;
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    }
    button:active { transform: scale(0.97); }
    .btn-ghost { background: rgba(30, 41, 59, 0.75); border-color: var(--border); color: #e2e8f0; padding: 7px 12px; font-size: 0.8rem; border-radius: 10px; }
    .btn-ghost:hover { border-color: var(--border-strong); background: rgba(51, 65, 85, 0.75); }
    .btn-primary { background: linear-gradient(135deg, #0ea5e9 0%, #4f46e5 100%); color: white; box-shadow: 0 8px 20px rgba(14, 165, 233, 0.25); }
    .btn-secondary { background: rgba(30, 41, 59, 0.9); border-color: var(--border); color: var(--text); }
    .btn-danger { background: rgba(127, 29, 29, 0.45); border-color: rgba(248, 113, 113, 0.3); color: #fecaca; }

    .controls { display: grid; grid-template-columns: 1.5fr 1fr 1fr; gap: 10px; margin-top: auto; }
    .history-list { display: flex; flex-direction: column; gap: 7px; max-height: 132px; overflow-y: auto; padding-right: 2px; }
    .history-item {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
      padding: 8px 11px; font-size: 0.85rem; color: #e2e8f0;
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
    }

    .modal-bg {
      display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.78);
      backdrop-filter: blur(8px); z-index: 60; place-items: center; padding: 16px;
    }
    .modal {
      background: var(--surface-solid); border: 1px solid var(--border-strong); border-radius: 20px;
      max-width: 740px; width: 100%; max-height: 82dvh; display: flex; flex-direction: column;
      padding: 20px; gap: 14px; box-shadow: 0 25px 60px rgba(0, 0, 0, 0.55);
    }
    .modal-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
    .filter-tabs { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .tab-btn { padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; background: rgba(30, 41, 59, 0.6); border: 1px solid var(--border); color: var(--muted); }
    .tab-btn.active { background: rgba(56, 189, 248, 0.16); border-color: var(--accent); color: var(--accent); }
    .modal input[type="text"] { width: 100%; padding: 11px 14px; border-radius: 12px; border: 1px solid var(--border-strong); background: #020617; color: var(--text); font-size: 0.94rem; outline: none; }
    .word-grid { display: flex; flex-wrap: wrap; gap: 7px; overflow-y: auto; padding-right: 4px; }
    .word-chip { background: #0b1222; border: 1px solid var(--border); padding: 6px 11px; border-radius: 10px; font-size: 0.82rem; color: #cbd5e1; cursor: pointer; }
    .word-chip.cal { border-color: rgba(74, 222, 128, 0.4); color: #bbf7d0; }

    @media (max-width: 900px) {
      body { padding: 12px; }
      .workspace { grid-template-columns: 1fr; gap: 14px; }
      .panel { padding: 14px; }
      .english-text { font-size: 1.25rem; }
      .controls { grid-template-columns: 1fr; }
      .kbd-hints { display: none; }
      .voice-controls { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">SB</div>
      <div class="brand-text">
        <h1>SignBridge <span class="brand-tag">ISL → English • V8</span></h1>
        <div class="brand-sub">Isolated-sign recognition with rule-based English grammar</div>
      </div>
    </div>

    <div class="header-actions">
      <div class="conn-badge">
        <span class="dot" id="connDot"></span>
        <span id="vocabBadge">262 Words • V8</span>
      </div>
      <button class="btn-secondary" style="padding:8px 14px;font-size:0.84rem;" onclick="openDict()">
        Dictionary
      </button>
    </div>
  </header>

  <main class="workspace">
    <section class="panel">
      <div class="video-stage is-ready" id="videoStage">
        <video id="camVideo" autoplay playsinline muted></video>
        <canvas id="overlayCanvas" class="overlay-canvas"></canvas>
        <div class="cam-prompt" id="camPrompt">
          <div>
            <div id="promptTitle" style="font-weight:700;font-size:1.05rem;margin-bottom:8px;">Loading Vision Models...</div>
            <div id="promptSub" style="color:var(--muted);font-size:0.86rem;margin-bottom:14px;">Initializing browser-side MediaPipe tracking.</div>
            <button class="btn-primary" id="enableCamBtn" style="display:none;" onclick="startCamera()">Enable Camera</button>
          </div>
        </div>
        <div class="hud-top">
          <span class="hud-pill ok" id="statusPill"><span class="pulse-dot"></span><span id="statusText">READY</span></span>
          <span class="hud-pill warn" id="framingPill">SHOW SHOULDERS</span>
        </div>
      </div>

      <div class="cand-bar">
        <div>
          <div class="cand-label">Live Recognition</div>
          <div class="cand-value" id="candText">Initializing models...</div>
        </div>
        <div class="kbd-hints">
          <span class="kbd">S Speak</span>
          <span class="kbd">Z Undo</span>
          <span class="kbd">C Clear</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div>
        <div class="section-head">
          <span class="section-title">Translated English</span>
          <button class="btn-ghost" id="copyBtn" onclick="copySentence()">Copy</button>
        </div>
        <div class="english-card" id="englishCard">
          <div class="english-text placeholder" id="englishBox">Sign a word to begin...</div>
        </div>
      </div>

      <div>
        <div class="section-head">
          <span class="section-title">Recognized ISL Glosses</span>
        </div>
        <div class="gloss-strip" id="glossBox">
          <span class="gloss-empty">No signs captured yet</span>
        </div>
      </div>

      <div class="speech-bar">
        <div class="speech-row">
          <label class="switch-wrap">
            <span class="switch">
              <input type="checkbox" id="autoSpeak" checked />
              <span class="slider"></span>
            </span>
            Auto-speak each confirmed word
          </label>
          <div class="rate-box">
            <span>Speed</span>
            <input type="range" id="rateSlider" min="0.8" max="1.4" step="0.1" value="1.0" oninput="document.getElementById('rateVal').textContent=this.value+'x'" />
            <span id="rateVal">1.0x</span>
          </div>
        </div>
        <div class="voice-controls">
          <select id="voiceSelect" aria-label="Speech Voice">
            <option value="">Default System Voice</option>
          </select>
          <button class="btn-ghost" onclick="testVoice()">Test Audio</button>
        </div>
      </div>

      <div>
        <div class="section-head">
          <span class="section-title">Recent Spoken Sentences</span>
        </div>
        <div class="history-list" id="historyList">
          <div class="gloss-empty">No sentences spoken yet.</div>
        </div>
      </div>

      <div class="controls">
        <button class="btn-primary" onclick="speakAndRefresh()">Speak &amp; Refresh (S)</button>
        <button class="btn-secondary" onclick="sendAction('undo')">Undo (Z)</button>
        <button class="btn-danger" onclick="sendAction('clear')">Clear (C)</button>
      </div>
    </section>
  </main>

  <div class="modal-bg" id="dictModal" onclick="if(event.target===this)closeDict()">
    <div class="modal">
      <div class="modal-top">
        <div>
          <strong style="font-size:1.08rem;">Supported ISL Signs</strong>
          <div style="font-size:0.78rem;color:var(--muted);margin-top:2px;">Click any word to hear it spoken aloud</div>
        </div>
        <button class="btn-secondary" style="padding:7px 14px;font-size:0.84rem;" onclick="closeDict()">Close</button>
      </div>

      <div class="filter-tabs">
        <button class="tab-btn active" id="tabAll" onclick="setDictFilter('all')">All Words</button>
        <button class="tab-btn" id="tabCal" onclick="setDictFilter('cal')">Calibrated Only</button>
      </div>

      <input type="text" id="dictSearch" placeholder="Search signs (e.g. hello, thankyou, hospital, water)..." oninput="renderDict()" />
      <div class="word-grid" id="wordGrid"></div>
    </div>
  </div>

  <script type="module">
    import { FilesetResolver, HandLandmarker, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

    const sid = (crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Math.random()).slice(2);
    const HAND_CONNS = [
      [0,1],[1,2],[2,3],[3,4],
      [0,5],[5,6],[6,7],[7,8],
      [5,9],[9,10],[10,11],[11,12],
      [9,13],[13,14],[14,15],[15,16],
      [13,17],[17,18],[18,19],[19,20],
      [0,17]
    ];

    let handLandmarker = null;
    let poseLandmarker = null;
    let lastVideoTime = -1;
    let sending = false;
    let lastEventId = 0;
    let allWords = [];
    let calibratedSet = new Set();
    let dictFilter = "all";
    let currentEnglish = "";
    let voices = [];

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function loadVoices() {
      if (!("speechSynthesis" in window)) return;
      voices = window.speechSynthesis.getVoices().filter(v => v.lang.startsWith("en"));
      const sel = document.getElementById("voiceSelect");
      const prev = sel.value;
      sel.innerHTML = '<option value="">Default System Voice</option>' +
        voices.map((v, idx) => `<option value="${idx}">${escapeHtml(v.name)} (${escapeHtml(v.lang)})</option>`).join("");
      if (prev) sel.value = prev;
    }

    if ("speechSynthesis" in window) {
      loadVoices();
      window.speechSynthesis.onvoiceschanged = loadVoices;
    }

    function speakText(text) {
      if (!text || !("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      const selIdx = document.getElementById("voiceSelect").value;
      if (selIdx !== "" && voices[Number(selIdx)]) {
        utter.voice = voices[Number(selIdx)];
      }
      utter.rate = parseFloat(document.getElementById("rateSlider").value) || 1.0;
      window.speechSynthesis.speak(utter);
    }

    window.testVoice = () => speakText("SignBridge audio is ready.");

    window.copySentence = async () => {
      if (!currentEnglish) return;
      try {
        await navigator.clipboard.writeText(currentEnglish);
        const btn = document.getElementById("copyBtn");
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      } catch (e) {}
    };

    window.openDict = async () => {
      document.getElementById("dictModal").style.display = "grid";
      if (!allWords.length) {
        const res = await fetch("/api/vocab");
        allWords = (await res.json()).words || [];
      }
      window.renderDict();
      document.getElementById("dictSearch").focus();
    };

    window.closeDict = () => { document.getElementById("dictModal").style.display = "none"; };

    window.setDictFilter = (mode) => {
      dictFilter = mode;
      document.getElementById("tabAll").classList.toggle("active", mode === "all");
      document.getElementById("tabCal").classList.toggle("active", mode === "cal");
      window.renderDict();
    };

    window.renderDict = () => {
      const q = document.getElementById("dictSearch").value.trim().toLowerCase();
      const filtered = allWords.filter(w => {
        if (dictFilter === "cal" && !calibratedSet.has(w)) return false;
        return w.toLowerCase().includes(q);
      });
      const grid = document.getElementById("wordGrid");
      if (!filtered.length) {
        grid.innerHTML = '<div class="gloss-empty">No matching signs found.</div>';
        return;
      }
      grid.innerHTML = filtered.map(w => {
        const isCal = calibratedSet.has(w);
        return `<span class="word-chip ${isCal ? "cal" : ""}" data-word="${escapeHtml(w)}">${escapeHtml(w)}${isCal ? " ★" : ""}</span>`;
      }).join("");
    };

    document.getElementById("wordGrid").addEventListener("click", (e) => {
      const chip = e.target.closest(".word-chip");
      if (chip && chip.dataset.word) speakText(chip.dataset.word);
    });

    document.getElementById("historyList").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-speak]");
      if (btn) speakText(btn.dataset.speak);
    });

    window.sendAction = async (cmd) => {
      const res = await fetch(`/api/action/${cmd}?sid=${encodeURIComponent(sid)}`, { method: "POST" });
      updateUI(await res.json());
    };

    window.speakAndRefresh = async () => {
      const res = await fetch(`/api/action/speak_refresh?sid=${encodeURIComponent(sid)}`, { method: "POST" });
      const data = await res.json();
      if (data.spoken) speakText(data.spoken);
      updateUI(data);
    };

    function drawLocalOverlay(hRes, pRes) {
      const video = document.getElementById("camVideo");
      const canvas = document.getElementById("overlayCanvas");
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, w, h);

      // Active signing zone guide (y = 0.85)
      ctx.save();
      ctx.setLineDash([8, 6]);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, h * 0.85);
      ctx.lineTo(w, h * 0.85);
      ctx.stroke();
      ctx.restore();

      if (pRes && pRes.landmarks && pRes.landmarks.length > 0) {
        const lm = pRes.landmarks[0];
        if (lm.length > 12) {
          // Nose
          ctx.fillStyle = "#fde047";
          ctx.beginPath();
          ctx.arc(lm[0].x * w, lm[0].y * h, 6, 0, Math.PI * 2);
          ctx.fill();

          // Shoulders / chest line
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(lm[11].x * w, lm[11].y * h);
          ctx.lineTo(lm[12].x * w, lm[12].y * h);
          ctx.stroke();

          ctx.fillStyle = "#38bdf8";
          [lm[11], lm[12]].forEach((pt) => {
            ctx.beginPath();
            ctx.arc(pt.x * w, pt.y * h, 6, 0, Math.PI * 2);
            ctx.fill();
          });
        }
      }

      if (hRes && hRes.landmarks) {
        hRes.landmarks.forEach((hand) => {
          ctx.strokeStyle = "rgba(74, 222, 128, 0.9)";
          ctx.lineWidth = 2.5;
          HAND_CONNS.forEach(([a, b]) => {
            ctx.beginPath();
            ctx.moveTo(hand[a].x * w, hand[a].y * h);
            ctx.lineTo(hand[b].x * w, hand[b].y * h);
            ctx.stroke();
          });
          ctx.fillStyle = "#f8fafc";
          hand.forEach((pt) => {
            ctx.beginPath();
            ctx.arc(pt.x * w, pt.y * h, 3.5, 0, Math.PI * 2);
            ctx.fill();
          });
        });
      }
    }

    function updateUI(data) {
      document.getElementById("connDot").classList.remove("offline");
      calibratedSet = new Set(data.calibrated || []);
      document.getElementById("vocabBadge").textContent = `${data.vocab_count} Words • ${calibratedSet.size} Calibrated`;

      const stage = document.getElementById("videoStage");
      const sp = document.getElementById("statusPill");
      document.getElementById("statusText").textContent = data.status;

      if (data.status === "LISTENING") {
        sp.className = "hud-pill listen";
        stage.className = "video-stage is-listening";
      } else if (data.status === "COOLDOWN") {
        sp.className = "hud-pill warn";
        stage.className = "video-stage is-cooldown";
      } else {
        sp.className = "hud-pill ok";
        stage.className = "video-stage is-ready";
      }

      const fp = document.getElementById("framingPill");
      fp.textContent = data.framing;
      fp.className = "hud-pill " + (data.framing === "FRAMING OK" ? "ok" : "warn");
      document.getElementById("candText").textContent = data.candidate;

      const gb = document.getElementById("glossBox");
      gb.innerHTML = data.glosses.length
        ? data.glosses.map(g => `<span class="gloss-chip">${escapeHtml(g)}</span>`).join("")
        : '<span class="gloss-empty">No signs captured yet</span>';

      currentEnglish = data.english || "";
      const eb = document.getElementById("englishBox");
      if (currentEnglish) {
        eb.textContent = currentEnglish;
        eb.classList.remove("placeholder");
      } else {
        eb.textContent = "Sign a word to begin...";
        eb.classList.add("placeholder");
      }

      const hl = document.getElementById("historyList");
      hl.innerHTML = data.history.length
        ? data.history.map(s => `
            <div class="history-item">
              <span>${escapeHtml(s)}</span>
              <div><button class="btn-ghost" data-speak="${escapeHtml(s)}" title="Speak again">🔊</button></div>
            </div>`).join("")
        : '<div class="gloss-empty">No sentences spoken yet.</div>';

      if (data.event_id > lastEventId) {
        lastEventId = data.event_id;
        const card = document.getElementById("englishCard");
        card.classList.add("flash");
        setTimeout(() => card.classList.remove("flash"), 450);
        if (document.getElementById("autoSpeak").checked && data.last_confirmed) {
          speakText(data.last_confirmed);
        }
      }
    }

    async function initMediaPipe() {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
      );

      for (const delegate of ["GPU", "CPU"]) {
        try {
          handLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate },
            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5
          });
          poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: "/models/pose_landmarker_full.task", delegate },
            runningMode: "VIDEO",
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5
          });
          break;
        } catch (err) {
          if (delegate === "CPU") throw err;
        }
      }
    }

    window.startCamera = async () => {
      const video = document.getElementById("camVideo");
      const prompt = document.getElementById("camPrompt");
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false
        });
        video.srcObject = stream;
        await video.play();
        prompt.style.display = "none";
        document.getElementById("candText").textContent = "Raise hand(s) and sign...";
        requestAnimationFrame(renderLoop);
      } catch (err) {
        document.getElementById("promptTitle").textContent = "Camera Access Needed";
        document.getElementById("promptSub").textContent = "Allow camera access so SignBridge can recognize your signs.";
        document.getElementById("enableCamBtn").style.display = "inline-flex";
      }
    };

    function sendLandmarks(hRes, pRes) {
      if (sending) return;
      sending = true;
      const hands = (hRes.landmarks || []).map(hand =>
        hand.map(pt => [Number(pt.x.toFixed(4)), Number(pt.y.toFixed(4)), Number(pt.z.toFixed(4))])
      );
      const handedness = (hRes.handedness || []).map(h =>
        (h[0] && (h[0].categoryName || h[0].displayName)) || "Right"
      );
      const pose = (pRes.landmarks && pRes.landmarks[0])
        ? pRes.landmarks[0].map(pt => [Number(pt.x.toFixed(4)), Number(pt.y.toFixed(4)), Number(pt.z.toFixed(4))])
        : null;

      fetch(`/api/landmarks?sid=${encodeURIComponent(sid)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hands, handedness, pose })
      })
        .then(r => r.ok ? r.json() : Promise.reject(r.status))
        .then(updateUI)
        .catch(() => document.getElementById("connDot").classList.add("offline"))
        .finally(() => { sending = false; });
    }

    function renderLoop() {
      const video = document.getElementById("camVideo");
      if (video.readyState >= 2 && handLandmarker && poseLandmarker) {
        const nowMs = performance.now();
        if (nowMs > lastVideoTime) {
          lastVideoTime = nowMs;
          const hRes = handLandmarker.detectForVideo(video, nowMs);
          const pRes = poseLandmarker.detectForVideo(video, nowMs);
          drawLocalOverlay(hRes, pRes);
          sendLandmarks(hRes, pRes);
        }
      }
      requestAnimationFrame(renderLoop);
    }

    (async () => {
      try {
        await initMediaPipe();
        await window.startCamera();
      } catch (err) {
        document.getElementById("promptTitle").textContent = "Model Load Error";
        document.getElementById("promptSub").textContent = String(err);
      }
    })();

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { window.closeDict(); return; }
      if (document.getElementById("dictModal").style.display === "grid") return;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === "s") window.speakAndRefresh();
      else if (k === "z") window.sendAction("undo");
      else if (k === "c") window.sendAction("clear");
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


def handle_exit(sig, frame):
    os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, handle_exit)
    port = int(os.environ.get("PORT", 8000))
    if os.environ.get("SPACE_ID") is None:
        timer = threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}"))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host="0.0.0.0", port=port)