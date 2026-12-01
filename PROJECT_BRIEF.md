# PROJECT_BRIEF — Maya (2D chat avatar)

## What it is
Maya, Sayan's personal AI manager: a 2D avatar framed from the thighs up, fully rigged, that chats, speaks and reacts with emotions. Runs locally on his PC and uses only free tools.

## Stack (all free)
- Art layers: Krita
- Rig + runtime: own zero-dependency WebGL2 mesh rig (`rig/maya-rig.js`), no editor needed
- App: Tauri 2 + React/TS
- Brain: Ollama local LLM (default) or OpenRouter free models
- Voice: whisper.cpp (speech to text), Kokoro or Piper (text to speech)

## Key files
- `maya_base_cutout.png`: base art (image 4, background removed, 1024×1536)
- `CODEX_PROMPT.md`: build prompt for the app
- `maya.psd`: layered art (36 layers)
- `rig/`: index.html (live demo), maya-rig.js (runtime), rig.json, parts/*.png
- Live demo: https://claude.ai/artifact/CJwpyzcdivq57sGhUTSyPD
- Run locally: double-click `rig/start-maya.bat` (file:// won't work: browsers block modules/fetch there)

## Layer plan (Krita, every hidden area painted in)
Hair: BackHair, SideHair_L/R, Bangs_Center, Bangs_L/R, FaceStrand
Face: Face, Ear_L/R, Mole, Blush, Nose
Eyes (each side): EyeWhite, Iris, Highlight, LidUpper, LidLower, Lashes, Brow
Mouth: LipUpper, LipLower, MouthInner, Teeth
Body: Neck, NeckShadow, Shirt, Collar_L/R, Chain, Pendant, Skirt, Thighs
Arms (each side): UpperArm, Forearm, Hand, Sleeve. Watch on the left wrist.

## Rig parameters (use these exact names, Codex depends on them)
HeadX, HeadY, HeadZ, BodyX, BodyY, BodyZ, Breath,
EyeL_Open, EyeR_Open, EyeSmile, EyeX, EyeY,
BrowL_Y, BrowR_Y, BrowForm, MouthOpen, MouthForm, MouthWide,
Blush, ArmL_Pose, ArmR_Pose (0 = rest, 1 = chin-rest or wave)
Physics: hair groups, FaceStrand, Chain/Pendant

## Status / checklist
- [x] Picked base image (image 4) and framing (thighs up)
- [x] Background removed
- [x] Split into layers: maya.psd (2048×3072, 36 layers in groups Body, Head, Eye_L/R, Mouth; Blush hidden)
- [ ] Krita touch-up: open maya.psd, fix right brow (it's mirrored), check strand edges
- [x] Rig built in code: head/body 3D turn, blink, smile, iris, brows, mouth (open/form/wide), hair + chain physics, arms, breath, 8 emotions
- [x] Rig fixes (Dec 1): right eye was baked into Bangs/FaceStrand (froze blink/gaze) -> scripts/fix_eye_overlap.py; head-turn warp no longer folds (far side squash ~28% -> ~11%, tune `rig.turnFollow`); side-hair step on turns fixed; lip sync: visemes + live audio analysis
- [x] Rig fixes 2 (Dec 1): cursor moves only the irises (`drv.followHead=true` for old head-follow); right eye area re-toned (no patch on blink); lid layers cleaned (no iris edge/drip); skirt hem + side seams + watch box cleaned; arm sway reduced (was exposing arm painted in Body/Skirt)
- [x] Art fixes 3 (Dec 1): neck (side-hair skin/collar/chain moved into Neck/Body, under-jaw smoothed, Bangs bottom feathered), dark seam lines on arms fixed (3px bleed under overlapping layers), thigh triangle under hem closed, collar hair remnants inpainted
- [x] Talking demo (Dec 1): chat (Claude brain in artifact / Ollama locally / scripted), Claude or browser voice with text-driven lip sync (voice.js), mic, captions; arm rig (Up/Bend/Fore/Wrist per arm, IK, elbow caps, sleeve follow), gestures: wave, hairTouch, adjustShirt, adjustCollar, touchNecklace, selfIntro, clasp, shrug, nod, shake + talk beats + idle gestures
- [ ] Codex Phase 0: wrap rig in React <Avatar/> inside Tauri
- [ ] Codex Phases 1–4: app, brain, voice, emotions

## Next steps
1. Run CODEX_PROMPT.md Phase 0 now, in parallel with the art work.
2. Tune rig feel in rig/maya-rig.js (ranges, physics k/c) if needed.
3. Hands: finger rig (HandL/R_Open: -1 pinch .. 1 open) on the one drawn pose; gestures pinch when grabbing. A real open-palm drawing would still beat it (ForgeGUI out of credits till Dec 11; reference uploaded as asset b8f90156).
Pipeline scripts: scripts/layers.py (masks and fills), export_psd.py (PSD and PNG export), fix_eye_overlap -> fix_lids_skirt -> fix_body_seams -> fix_arms (run all on fresh PNG export; they edit rig.json).
API: drv.play('wave'), drv.setEmotion(), drv.attachAudio(node), drv.setViseme(); voice.js Speaker/LipSync; rig.solveArm(side,x,y,fore).
Open: small collar/neck-side seams only at big head turns (HeadX > ~0.3).
