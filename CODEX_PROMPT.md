You are building "Maya": a local Windows desktop app showing a fully rigged 2D anime-style woman (framed from the thighs up) who chats in character, speaks with voice, and shows emotions. Everything must be FREE and run locally. No paid APIs, no Live2D.

## Stack (do not change without asking)
- Tauri 2 + React + TypeScript (Vite). Rust backend.
- Puppet runtime: the provided `rig/` folder (zero-dependency WebGL2): `maya-rig.js` (MayaRig, IdleDriver, PARAMS, EMOTIONS), `rig.json`, `parts/*.png`. Copy it into `src/avatar/rig/` and serve the files as static assets. Do NOT rewrite the deformers; only extend them.
- LLM: Ollama on localhost by default (model set in config). Optional OpenRouter provider limited to `:free` models. Both behind one `LlmProvider` interface.
- STT: whisper.cpp (local), push-to-talk.
- TTS: Kokoro (local) with Piper as fallback. Both return PCM/WAV.

## Phase 0: runtime check (STOP and report before Phase 1)
1. Open `rig/index.html` through the Vite dev server. Confirm the avatar renders, blinks, follows the cursor, and that "Talk demo" and the emotion buttons work.
2. Report the frame rate at 1080p and any WebGL errors in the console.
3. Wrap `MayaRig` + `IdleDriver` in a React component `<Avatar/>`. It owns the requestAnimationFrame loop and exposes `setEmotion(name, intensity)`, `setMouthLevel(0..1 | null)`, `lookAt(x, y)` and `setParam(name, v)`.

## Phase 1: avatar window
- Frameless, transparent, always-on-top window showing only the puppet. Drag to move. Tray menu: show/hide, click-through on/off, quit. Remember position and scale.
- `IdleDriver` (from maya-rig.js) already does breathing, blinks, saccades, sway and emotion blending. `AvatarController` (TS) is the ONLY code that talks to it. Exact param names:
  HeadX, HeadY, HeadZ, BodyX, BodyY, BodyZ, Breath, EyeL_Open, EyeR_Open, EyeSmile, EyeX, EyeY, BrowL_Y, BrowR_Y, BrowForm, MouthOpen, MouthForm, MouthWide, Blush, ArmL_Pose, ArmR_Pose
  Ranges: -1..1 for angles and forms, 0..1 for open, blush and poses. Unknown names are skipped with a single warning (the art may be missing some).
- Idle layer, always on: breathing (sine, about 0.25 Hz), random blinks every 2–6 s (100 ms close, 150 ms open, sometimes a double blink), small eye saccades, slight head sway, eyes and head gently follow the mouse cursor.
- All motion is eased with critically damped springs, never snapping. Each layer (idle, emotion, gesture, lipsync) writes target values; the controller blends them by priority every frame.

## Phase 2: brain
- Chat panel (small, toggle with a hotkey) and push-to-talk hotkey.
- The system prompt makes the LLM reply ONLY in this JSON:
  `{"text": string, "emotion": "neutral|happy|sad|angry|surprised|shy|thinking|smug", "intensity": 0..1, "gesture": "none|nod|shake|chin_rest|wave|tilt"}`
  Validate the JSON. If it's invalid, retry once, then fall back to `{text: raw, emotion: "neutral"}`.
- Persona: Maya, Sayan's personal AI manager. Confident, calm, slightly teasing, efficient. Persona lives in `persona.md` and can be edited.
- Memory: SQLite holding the last N messages plus a "facts" table the LLM can add to through a tool call.
- Streaming: start TTS on the first full sentence, don't wait for the whole reply.

## Phase 3: voice and lip sync
- TTS audio plays through WebAudio. An AnalyserNode drives MouthOpen from RMS (with noise gate, attack 30 ms, release 80 ms) and MouthWide from a spectral-centroid estimate (high = wide "i/e", low = round "o/u").
- A little head bob tied to speech energy. Blink rate drops while she speaks.

## Phase 4: emotions and gestures
- `emotions.json` maps each emotion to target params (e.g. happy: EyeSmile 0.8, MouthForm 0.7, BrowForm 0.3; shy: Blush 1, EyeX -0.4, HeadZ 0.2; thinking: EyeY 0.5, ArmL_Pose 1). Scale by intensity and decay back to neutral over about 4 s after speech ends.
- Gestures are short keyframed clips (JSON) run by the gesture layer.

## Rules
- Config in `config.toml` (model, voices, hotkeys, scale). No secrets in the repo.
- Keep a `PROJECT_BRIEF.md` (max ~60 lines: what it is, how to run, key files, status, next steps) and update it at the end of each phase.
- Small commits per phase. Show only diffs in your summaries.
- For lip sync, call `driver.setMouthLevel(rms)` each frame while TTS plays, and `null` when it stops.
- Emotion presets live in `EMOTIONS` in maya-rig.js. Edit them there.
