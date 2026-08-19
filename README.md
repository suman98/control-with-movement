# VisionControl

Webcam gestures as keyboard and mouse input. Hand and body gestures are
detected with MediaPipe, debounced into semantic events, and replayed as real
input events with pynput.

Everything runs **locally**. No cloud APIs, no frames leave the machine.

```
Webcam → OpenCV → MediaPipe → Landmark processing → Gesture recognition
       → Action mapping → Keyboard / mouse events
```

---

## 1. Project overview

| Layer | Package | Responsibility |
|---|---|---|
| Capture | [vision/camera.py](vision/camera.py) | Webcam frames, resolution, mirroring, FPS |
| Models | [vision/models.py](vision/models.py) | Downloads and caches the MediaPipe `.task` bundles |
| Landmarks | [vision/hand_tracker.py](vision/hand_tracker.py), [vision/pose_tracker.py](vision/pose_tracker.py) | MediaPipe Hands / Pose → plain dataclasses |
| Features | [gestures/hand_gestures.py](gestures/hand_gestures.py), [gestures/pose_gestures.py](gestures/pose_gestures.py) | Landmarks → finger extension, pinch, palm orientation, lean, height |
| Recognition | same modules | Small detector classes, each scoring one gesture 0..1 |
| Timing | [gestures/gesture_engine.py](gestures/gesture_engine.py) | Smoothing, min duration, cooldown, debounce, START/HOLD/REPEAT/END events |
| Output | [actions/](actions/) | Keyboard, mouse, virtual mouse, YAML-driven action dispatch |
| UI | [ui/overlay.py](ui/overlay.py) | Landmark drawing + HUD |
| Wiring | [main.py](main.py) | Modes, hotkeys, main loop, shutdown |
| Demo game | [game/](game/), [play.py](play.py) | Endless runner that plays on `config/subway_surfers.json` ([§12](#12-subway-runner-demo-game)) |

Layers only depend downwards: `ui` and `actions` know nothing about MediaPipe,
`gestures` knows nothing about pynput, `vision` knows nothing about gestures.
`game/` depends on `config_loader` and (for `--vision`) `vision`/`gestures`, but
nothing depends on `game/` - it is a consumer of the config, not a layer.

```text
vision-control/
├── main.py                 # CLI, modes, main loop
├── play.py                 # Subway Runner demo game entry point
├── config_loader.py        # YAML load + deep merge + profiles
├── requirements.txt
├── README.md
├── config/
│   ├── gestures.yaml        # ALL tuning + mappings live here
│   └── subway_surfers.json  # body-control profile for the demo game
├── models/                 # .task bundles, downloaded on first run
├── vision/                 # camera.py, hand_tracker.py, pose_tracker.py, models.py
├── gestures/               # hand_gestures.py, pose_gestures.py, gesture_engine.py
├── actions/                # keyboard.py, mouse.py, action_manager.py
├── ui/                     # overlay.py
└── game/                   # world.py, renderer.py, controls.py (§12)
```

---

## 2. Requirements

* **Python 3.11 – 3.14.** Any version MediaPipe ships a wheel for; check with
  `python3 --version`.
* A webcam.
* OS permission to *generate* input (see [§4](#4-webcam-and-permission-setup)).
* Network access **once**, to fetch the MediaPipe model bundles (see below).

Dependencies (`requirements.txt`): `opencv-python`, `mediapipe`, `numpy`,
`pynput`, `PyYAML`.

VisionControl uses the **MediaPipe Tasks API** (`mediapipe.tasks`), not the
legacy `mediapipe.solutions` API, which was removed in MediaPipe 0.10.20+. Any
0.10.x release works.

### Model bundles

The Tasks API loads models from `.task` files rather than from the wheel. On
first run VisionControl downloads what the active mode needs into `models/`:

| File | Used by | Size |
|---|---|---|
| `hand_landmarker.task` | HAND_CONTROL, MOUSE_CONTROL | ~7.8 MB |
| `pose_landmarker_lite\|full\|heavy.task` | BODY_CONTROL (per `model_complexity` 0/1/2) | ~6–30 MB |

This is the only network access in the whole application; frames never leave the
machine. To pre-seed or work offline, download the bundles manually from
`https://storage.googleapis.com/mediapipe-models/...` into `models/`, or point
`mediapipe.models.hand_landmarker` / `.pose_landmarker` at your own copies and
set `mediapipe.models.allow_download: false`.

---

## 3. Installation

```bash
cd vision-control
python3 -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Verify without touching your keyboard:

```bash
python main.py --dry-run           # recognises gestures, generates no input
```

---

## 4. Webcam and permission setup

**Camera index.** `camera.index: 0` is the built-in camera. If you have several,
try `python main.py --camera 1`.

**macOS.** Two separate permissions are needed:
* *System Settings → Privacy & Security → Camera* → allow your terminal / IDE.
* *System Settings → Privacy & Security → Accessibility* → allow the same app.
  Without this, pynput silently generates nothing.

**Linux.** The user must be in the `video` group for `/dev/video*`. On Wayland,
pynput cannot inject events into other applications; use an X11 session.

**Windows.** *Settings → Privacy → Camera*. No extra permission is needed for
input injection.

**Framing.** Sit so your hand is 40–80 cm from the camera and well lit from the
front. For `BODY_CONTROL`, step back until head to hips are in frame. Backlight
(a window behind you) is the most common cause of poor tracking.

---

## 5. Running the application

```bash
python main.py                        # default: HAND_CONTROL, overlay on
python main.py --mode MOUSE_CONTROL   # virtual mouse
python main.py --mode BODY_CONTROL    # pose gestures
python main.py --profile gaming       # alternative mapping profile
python main.py --no-overlay           # headless, lower CPU
python main.py --dry-run              # recognise only, no input generated
python main.py --disarmed             # start with input generation off
python main.py --list-actions         # print available action types
python main.py --camera 1 --width 640 --height 360
```

### Modes

| Mode | Runs | Purpose |
|---|---|---|
| `DISABLED` | no inference at all | camera preview only |
| `HAND_CONTROL` | Hands | hand gestures → keys/clicks |
| `BODY_CONTROL` | Pose | body gestures → keys |
| `MOUSE_CONTROL` | Hands | index finger drives the cursor, pinch clicks |

Only the model a mode needs is loaded and run, so `BODY_CONTROL` never pays for
hand inference and vice versa.

### Hotkeys (overlay window focused)

| Key | Action |
|---|---|
| `0` `1` `2` `3` | DISABLED / HAND / BODY / MOUSE mode |
| `e` | arm / disarm input generation |
| `o` | toggle the overlay window |
| `h` | toggle the help panel |
| `Esc` | **emergency stop** — release everything, disable input |
| `q` | quit |

With `--no-overlay` there is no window to receive keys, so a **global** listener
is started instead: `Esc` = emergency stop, `F9` = quit. `Ctrl+C` always works.
Set `hotkeys.global_listener: false` to opt out.

---

## 6. Available gestures

### Hand ([gestures/hand_gestures.py](gestures/hand_gestures.py))

| Gesture | How to make it |
|---|---|
| `open_palm` | all five fingers extended |
| `fist` | all fingers folded |
| `thumb_up` | fist, thumb extended and pointing up |
| `thumb_down` | fist, thumb extended and pointing down |
| `pointing` | index extended, others folded, any direction |
| `point_left` / `point_right` / `point_up` / `point_down` | pointing, with a dominant direction |
| `peace` | index + middle extended and spread apart |
| `pinch` | thumb tip touches index tip, other fingers relaxed |
| `ok_sign` | pinch **and** middle + ring + pinky extended |
| `three_fingers` | index + middle + ring extended, pinky folded |
| `four_fingers` | four fingers extended, thumb folded |
| `rock`, `call_me` | examples defined purely in YAML (`custom_gestures:`) |

Directions are as *you* see them on the mirrored preview: point to your right,
`point_right` fires.

### Body ([gestures/pose_gestures.py](gestures/pose_gestures.py))

| Gesture | How to make it |
|---|---|
| `left_hand_raised` / `right_hand_raised` | wrist above the shoulder on that side |
| `both_hands_raised` | both, and the single-hand gestures are suppressed |
| `lean_left` / `lean_right` | tilt the torso past `pose.lean_angle` degrees |
| `crouch` | drop below the adaptive standing baseline |
| `standing` | upright, centred, settled, arms calm |
| `jump` | fast upward movement of the shoulder line |
| `jump_left` / `jump_right` | a jump combined with a sideways step or lean; suppresses the plain `jump`, `lean_*` and `step_*` it also satisfies |
| `step_left` / `step_right` | the whole body travels sideways from its centre line, feet-first rather than by leaning |
| `arm_movement` | wrist speed above `pose.arm_speed` |

Left/right are *your* left and right; the mirrored frame is corrected via
`mediapipe.mirror_sides`.

---

## 7. Configuration

Everything lives in [config/gestures.yaml](config/gestures.yaml). Nothing in this
file requires a Python change. **YAML or JSON** both work - pass any file with
`--config`, and a `.json` extension is parsed as JSON:

```bash
python main.py --config config/subway_surfers.json
```

[config/subway_surfers.json](config/subway_surfers.json) is a ready-made
body-control profile for endless runners (Subway Surfers, Temple Run, Sonic
Dash). It maps body positions to arrow keys, and documents each trigger inline
with a `description` field:

| Trigger | Body position | Sends |
|---|---|---|
| `jump` | both feet leave the ground, straight up | `up` |
| `jump_left` / `jump_right` | jump while stepping or leaning to that side | `left`+`up` / `right`+`up`, as two taps |
| `crouch` | duck / roll: bend knees, shoulders drop below the baseline | `down` |
| `lean_left` / `lean_right` | torso tilt, feet planted: one lean = one lane | `left` / `right` |
| `both_hands_raised` | both wrists above both shoulders | `space` (hoverboard) |
| `standing` | neutral - deliberately bound to nothing | – |

Stand still for ~2 s after launch: the recognizer learns your standing height
and centre line, and every threshold is measured against those baselines, so the
profile works at any height or camera distance. Lane changes default to leaning;
`step_left` / `step_right` are detected but left unmapped, so switch the mapping
if you prefer sidestepping.

| Section | What it controls |
|---|---|
| `app` | start mode, whether input starts armed, active profile |
| `camera` | index, resolution, FPS, mirroring, backend, buffer size |
| `mediapipe` | model bundle paths, detection/presence/tracking confidence, `detect_every_n`, side mirroring |
| `engine` | `min_confidence`, `smoothing_alpha`, `min_duration`, `cooldown`, `release_grace`, `repeat_interval` |
| `hand` | finger-extension ramps, pinch thresholds, pointing dominance |
| `pose` | raise margin, lean angle, crouch/jump thresholds, baseline adaptation |
| `mouse` | virtual mouse: region, sensitivity, smoothing, dead zone, pinch click/drag |
| `overlay` | window name, what to draw, panel alpha, font scale |
| `hotkeys` | key bindings and the global listener |
| `gestures` | **gesture → action mappings** |
| `custom_gestures` | new hand gestures declared by finger pattern |
| `profiles` | named overlays on any of the above (`--profile gaming`) |

### Timing knobs (the anti-spam machinery)

| Option | Effect |
|---|---|
| `min_duration` | how long a gesture must be held before it fires at all |
| `cooldown` | minimum time before the *same* gesture may fire again |
| `release_grace` | how long a detection may drop out before the gesture is released |
| `repeat_interval` | if > 0, auto-repeat while held (arrow keys); 0 = fire once |
| `smoothing_alpha` | EMA on confidence; lower = steadier, slower |

A held thumbs-up therefore presses `space` **once**, not once per frame.
Any of these can be overridden per gesture:

```yaml
gestures:
  point_left:
    action: key_press
    key: left
    repeat_interval: 0.25   # auto-repeat while held
    cooldown: 0.20
    min_duration: 0.12
```

### Virtual mouse

```yaml
mouse:
  hand: any            # right | left | any
  region: {x_min: 0.20, x_max: 0.80, y_min: 0.20, y_max: 0.80}
  sensitivity: 1.0     # >1 amplifies motion about the region centre
  smoothing: 0.35      # per-frame fraction of the way to the target
  deadzone: 3.0        # px of jitter ignored
  max_step: 220.0      # px/frame cap, prevents teleports on tracking glitches
  pinch_click: true    # pinch = click, pinch-and-hold = drag
  drag_delay: 0.35     # s pinched before it becomes a drag
```

The mapped region is drawn on the overlay in `MOUSE_CONTROL`. A smaller region
means less hand travel for a full screen sweep. Coordinates are clamped to the
screen, so the cursor can never be lost off-screen.

---

## 8. Keyboard / mouse mappings

Shipped defaults:

| Gesture | Action | Target |
|---|---|---|
| `thumb_up` | `key_press` | `space` |
| `thumb_down` | `key_press` | `backspace` |
| `fist` | `key_press` | `esc` |
| `peace` | `key_press` | `enter` |
| `point_left` / `point_right` / `point_up` / `point_down` | `key_press` (auto-repeat) | arrow keys |
| `open_palm` | `key_hold` | `shift` (held while the palm is open) |
| `pinch` | `mouse_click` | left button |
| `ok_sign` | `hotkey` | `ctrl+s` |
| `three_fingers` / `four_fingers` | `mouse_scroll` | scroll down / up |
| `left_hand_raised` / `right_hand_raised` | `key_press` | `a` / `d` |
| `both_hands_raised` | `key_press` | `r` |
| `lean_left` / `lean_right` | `key_hold` | `q` / `e` |
| `crouch` | `key_hold` | `c` |
| `jump` | `key_press` | `space` |

### Action types

| Action | Keys | Behaviour |
|---|---|---|
| `key_press` | `key:` or `keys:` | tap on start (and on each repeat tick) |
| `key_hold` | `key:` | press on start, release on end |
| `key_release` | `key:` | release a key |
| `hotkey` | `keys: [ctrl, shift, n]` | combo tap |
| `sequence` | `keys: [left, up]`, `delay:` | tap keys one after another - two discrete inputs, unlike `hotkey` which holds them together |
| `text` | `text: "hi"` | type a literal string |
| `mouse_click` | `button:`, `count:` | click |
| `mouse_hold` | `button:` | press on start, release on end (drag) |
| `mouse_scroll` | `dx:`, `dy:`, `interval:` | scroll, repeating while held |
| `mouse_move` | `dx:`, `dy:`, `interval:` | relative cursor nudge |
| `mode` | `mode: MOUSE_CONTROL` | switch mode by gesture |
| `toggle` / `enable` / `disable` | – | arm / disarm input generation |
| `none` | – | recognise but do nothing (useful while tuning) |

Key names are pynput names plus friendly aliases: `space`, `esc`/`escape`,
`enter`/`return`, `left`/`arrow_left`, `ctrl`/`control`, `cmd`/`win`/`super`,
`page_up`, `f1`…`f20`, `media_volume_up`, or any single character. Combos may be
written `"ctrl+s"` or `[ctrl, s]`. `python main.py --list-actions` prints the
registered action types.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | You are running code written against the legacy API. VisionControl uses `mediapipe.tasks`; make sure these files are current and `pip install -r requirements.txt` succeeded. |
| `Could not download the 'hand_landmarker' model` | No network / proxy. Download the `.task` file from the printed URL into `models/`, or set `mediapipe.models.*` to a local path. |
| `pip install mediapipe` fails | No wheel for your interpreter. Create the venv with a version MediaPipe supports (3.11–3.14). |
| `Could not open camera index 0` | Another app holds the camera; close it. Try `--camera 1`, or `camera.backend: avfoundation` (macOS) / `dshow` (Windows). |
| Camera opens, but nothing is typed | macOS: grant **Accessibility** to your terminal. Also check you are not in `--dry-run`, and that the HUD says `ARMED` (press `e`). |
| Gestures fire twice | Raise `engine.cooldown` and `engine.min_duration`. |
| Gestures never fire | Lower `engine.min_confidence`; watch the confidence value on the HUD. |
| A gesture flickers on and off | Raise `engine.release_grace` and lower `engine.smoothing_alpha`. |
| A key got stuck down | Press `Esc` (emergency stop) — it releases every held key and button. |
| Low FPS | `camera.width/height: 640/360`, `mediapipe.hands.model_complexity: 0`, `mediapipe.detect_every_n: 2`, `--no-overlay`. |
| Cursor jitters | Lower `mouse.smoothing`, raise `mouse.deadzone`. |
| Cursor cannot reach screen edges | Widen `mouse.region` or raise `mouse.sensitivity`. |
| Body left/right swapped | Flip `mediapipe.mirror_sides` between `true` and `false`. |
| Hand left/right swapped (mouse `hand: right` picks the wrong one) | Flip `mediapipe.mirror_handedness`. |
| Pose gestures never fire | Step back until hips and shoulders are visible; raise `pose.min_visibility` tolerance by lowering it. |
| Nothing works on Wayland (Linux) | pynput cannot inject input under Wayland; use an X11 session. |

Run with `--log-level DEBUG` to see every generated key and mouse event.

---

## 10. How to add a custom gesture

**Option A — YAML only (no code).** Declare the finger pattern:

```yaml
custom_gestures:
  spider_man:
    extended: [thumb, index, pinky]
    folded: [middle, ring]

gestures:
  spider_man:
    action: hotkey
    keys: [ctrl, alt, t]
```

`extended` / `folded` / `any` take finger names (`thumb`, `index`, `middle`,
`ring`, `pinky`); `pinched: true|false` adds a thumb–index contact requirement.

**Option B — a detector class** when the gesture needs geometry, not just
finger states. Subclass `GestureDetector` and return a confidence:

```python
# gestures/my_gestures.py
from gestures.hand_gestures import GestureDetector, HandFeatures

class TiltedPalmDetector(GestureDetector):
    name = "tilted_palm"
    priority = 0.2                      # breaks ties with overlapping gestures

    def detect(self, features: HandFeatures) -> float:
        if features.n_extended < 4:
            return 0.0
        tilt = abs(float(features.palm_direction[0]))   # sideways palm
        return min(1.0, tilt * 1.5)
```

Register it in `VisionControlApp.__init__` next to `build_default_detectors()`:

```python
detectors.append(TiltedPalmDetector())
```

or at runtime: `app.engine.hand_recognizer.add_detector(TiltedPalmDetector())`.
Body gestures work the same way with `PoseGestureDetector` and
`pose_recognizer.add_detector(...)`.

`HandFeatures` gives you `extension` / `extended` per finger, `pinch_ratio`,
`palm_normal`, `facing_camera`, `palm_direction`, `index_direction`,
`thumb_direction`, `spread`, `scale`, `index_tip`, `wrist` and `handedness` —
all scale-normalised, so they do not change when the hand moves closer to the
camera. `PoseFeatures` gives `lean_deg`, `left_raise`, `right_raise`,
`height_delta`, `vertical_speed`, `arm_speed`, `knee_bend` and `torso`.

Then map the new name in `gestures:` and it is live.

---

## 11. How to add a custom action

Register a handler — no other module changes:

```python
# actions/my_actions.py
from actions.action_manager import ActionManager
from gestures.gesture_engine import GesturePhase

@ActionManager.register("volume_step")
def volume_step(manager, event, spec):
    if event.phase not in (GesturePhase.START, GesturePhase.REPEAT):
        return None
    key = "media_volume_up" if float(spec.get("step", 1)) > 0 else "media_volume_down"
    for _ in range(abs(int(spec.get("step", 1)))):
        manager.keyboard.tap(key)
    return f"VOLUME {'UP' if 'up' in key else 'DOWN'}"      # HUD label
```

Import it once (e.g. at the top of `main.py`) so the decorator runs, then use it:

```yaml
gestures:
  three_fingers:
    action: volume_step
    step: 2
```

A handler receives `(manager, event, spec)`: `manager` exposes `keyboard`,
`mouse`, `mode_callback` and `enable_callback`; `event.phase` is `START`,
`HOLD`, `REPEAT` or `END` — handle `END` if the action holds something down;
`spec` is the YAML dict. The string you return is shown as `Action:` on the HUD.
Unknown action names are reported as warnings at startup rather than crashing
mid-gesture.

---

## 12. Subway Runner demo game

[play.py](play.py) is a small endless runner - jump, duck and change lanes to
dodge trains, barriers and high bars - built specifically to run on
[config/subway_surfers.json](config/subway_surfers.json), so the gesture config
from [§7](#7-configuration) has something to control. It needs `pygame-ce`
(`pip install pygame-ce`; see the note in `requirements.txt` about why not
plain `pygame`).

### Two ways to play

**Two processes** - VisionControl presses real keys, the game just receives
them, same as any other application:

```bash
# terminal 1
python main.py --config config/subway_surfers.json
# terminal 2
python play.py
```

The game window needs focus, and the OS must allow VisionControl to generate
input (see [§4](#4-webcam-and-permission-setup)). This is the setup the config
file is written for, and it works with any game, not just this one.

**One process** - the camera and gesture engine run inside the game and feed
it commands directly, with no OS key events at all:

```bash
python play.py --vision
```

No accessibility permission needed this way, but it only controls this game.
Press `R` to restart after a crash, `Esc`/`Q` to quit. `--no-preview` hides the
camera inset, `--seed N` fixes the obstacle sequence, `--config` points at a
different gesture file.

### How the config drives the game

[game/controls.py](game/controls.py) reads each gesture's `key`/`keys` from the
*same* config VisionControl uses and translates them to game commands with one
table:

| Key the config sends | Game command |
|---|---|
| `left` | lane left |
| `right` | lane right |
| `up` | jump |
| `down` | duck |
| `space` | hoverboard (smash through one train) |

`jump_left` sends `["left", "up"]` via the `sequence` action ([§8](#8-keyboard--mouse-mappings));
the game reads that as a lane change immediately followed by a jump - the same
two-command sequence a human mashing arrow keys would produce. Remap a gesture
to different arrow keys in the JSON and both the real key presses *and* the
in-game action change together, no code edit needed.

### Design notes

* [game/world.py](game/world.py) is the whole simulation - no pygame import,
  no MediaPipe import - so the rules (jumping clears a barrier but not a high
  bar, a train is solid, a duck is a timed pose and not a held key) are unit
  tested headlessly.
* Level generation spawns *waves*, not single obstacles, and every wave leaves
  at least one lane clear by construction; wave spacing accounts for how much
  track each wave actually occupies, so two waves can never overlap into a
  wall with no way through.
* [game/renderer.py](game/renderer.py) does the entire pseudo-3D look with one
  perspective-divide function (`Renderer.project`) - no 3D engine.

---

## Safety

* `Esc` is an unconditional emergency stop: it releases every held key and mouse
  button, disables input generation and drops to `DISABLED` mode. It works from
  the overlay window, and globally when the overlay is off.
* Held keys are tracked, so a crash, a mode switch, a disable or `Ctrl+C` always
  releases them — a stuck modifier is the worst failure mode of a gesture
  controller and is guarded at every exit path.
* `--dry-run` recognises everything and generates nothing; `--disarmed` starts
  in a safe state.
* Repeated presses are prevented by design: a gesture fires once on START and
  only repeats if you explicitly set `repeat_interval`.

## Performance notes

* One `cvtColor` per frame, shared by both trackers; the frame is annotated in
  place, never copied for drawing.
* The RGB buffer is marked non-writeable so MediaPipe can process it by
  reference.
* Only the model the current mode needs is created (lazily), downloaded and run.
* MediaPipe Tasks runs in VIDEO mode, so it tracks between frames instead of
  re-detecting, and uses the GPU delegate where the platform provides one.
* `mediapipe.detect_every_n: 2` halves inference cost by reusing the previous
  landmarks; the gesture engine is time-based, so timing stays correct.
* `model_complexity: 0` for hands is the largest single CPU saving.
* `--no-overlay` removes all drawing and the window compositing cost.

## Extending further

The layer split is what makes these cheap: face/eye trackers are new modules in
`vision/` plus a recognizer in `gestures/`; voice commands are a new event source
feeding `ActionManager`; multi-user support means keeping one recognizer per
tracked person; game- or app-specific bindings already exist as `profiles:`.
