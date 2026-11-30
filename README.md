# Maya

A personal AI manager avatar: a 2D, fully rigged character (thigh-up) that chats, speaks and reacts with emotions. Runs locally and uses only free tools.

## Run the rig demo
Windows: double-click `rig/start-maya.bat` (starts a small local server and opens the demo).
Any OS: `cd rig && python -m http.server 8080`, then open http://localhost:8080/index.html.
Opening `index.html` directly from disk will not work: browsers block modules and `fetch` on `file://`.

## What's here
- `rig/maya-rig.js`: zero-dependency WebGL2 mesh-deform rig + `IdleDriver` (blinks, breathing, emotions, eye tracking, lip sync)
- `rig/rig.json`, `rig/parts/`: layer layout and textures
- `scripts/`: art pipeline (layer split, PSD export, layer cleanup)
- `CODEX_PROMPT.md`: build plan for the desktop app (Tauri 2 + React/TS)
- `PROJECT_BRIEF.md`: status and next steps

## Rig API (short)
```js
import { MayaRig, IdleDriver } from './maya-rig.js';
const rig = new MayaRig(canvas, '.'); await rig.load();
const drv = new IdleDriver(rig);
drv.setEmotion('happy');           // neutral, happy, sad, angry, surprised, shy, thinking, smug
drv.lookAt(x, y);                  // -1..1, eyes follow (drv.followHead = true to turn the head too)
drv.attachAudio(audioElOrNode);    // live lip sync from TTS audio
drv.setViseme('O');                // A, E, I, O, U, M
// each frame: drv.update(dt); rig.update(dt); rig.render();
```
