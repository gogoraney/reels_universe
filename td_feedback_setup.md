# TouchDesigner — Texture Feedback Cascade Network

Reference effect: "Claude CANT do this in 10 minutes" — layered image stack that trails
between hands as they separate after a clap.

---

## 1. OSC In CHOP — receiving Python data

1. **Add** `OSC In CHOP`
   - Address: `127.0.0.1`  Port: `9000`
   - Rename it **`oscin_hands`**

2. **Add** `Select CHOP` after it — rename **`sel_hands`**
   - Channel Names list:
     ```
     /hand/left/x
     /hand/left/y
     /hand/right/x
     /hand/right/y
     /hand/distance
     /hand/spread
     /hand/velocity
     /hand/clap
     ```
   - Rename Channels to shorter names:
     ```
     lx  ly  rx  ry  dist  spread  vel  clap
     ```

3. **Add** `Math CHOP` — rename **`math_remap`**
   - Connect `sel_hands` → `math_remap`
   - Purpose: remap `lx/rx` (0→1) to pixel space if needed later.
   - For now, leave in normalised 0–1 range.

---

## 2. Clap trigger — latch & envelope

We need the clap to trigger an envelope that drives the feedback amount smoothly.

1. **Add** `Select CHOP` → **`sel_clap`** (channel: `clap`)

2. **Add** `Trigger CHOP` → **`trig_clap`**
   - Attack: 0.05 s  |  Decay: 0.1 s  |  Sustain: 0  |  Release: 0.8 s
   - This gives the cascade a soft start and long tail.

3. **Add** `Math CHOP` → **`math_clap_gain`**
   - Multiply by a master gain constant (e.g. 0.9) — used later as the
     feedback mix amount. Cap at 1.

4. Connect: `sel_clap → trig_clap → math_clap_gain`

---

## 3. Feedback TOP network (core cascade)

### Node graph

```
[webcam_in TOP] ──────────────────────────────────────────────────────┐
                                                                       ↓
[feedback_delay TOP] → [xform_trail TOP] → [level_trail TOP] → [comp_main TOP] → [null_out TOP]
        ↑                                                              │
        └──────────────────────────────────────────────────────────────┘
```

### Step-by-step

**A. Camera input**

1. `Video Device In TOP` → rename **`webcam_in`**
   - Device: your webcam  |  Resolution: 1280×720

**B. Feedback node**

2. `Feedback TOP` → rename **`feedback_delay`**
   - Target TOP: (leave blank for now — we will set this after wiring)
   - The Feedback TOP injects the *previous frame's output* back into the network.

**C. Transform the feedback layer**

3. `Transform TOP` → rename **`xform_trail`**
   - Connect: `feedback_delay → xform_trail`
   - Parameters (all are CHOP-driven — see Section 4):
     - **Scale X/Y**: `1.0` (we'll drive this from spread)
     - **Translate X**: `0`
     - **Translate Y**: `0`
     - **Rotate**: `0`
   - This transform nudges and scales each "ghost" layer slightly per frame,
     creating the fanning / stacking illusion.

**D. Opacity decay on the feedback**

4. `Level TOP` → rename **`level_trail`**
   - Connect: `xform_trail → level_trail`
   - **Opacity**: `0.88`  (controls how fast the trail fades — lower = shorter)
   - **Brightness**: `0.97` (slight darkening per echo)
   - Later: drive Opacity from `math_clap_gain` so trail only persists after clap.

**E. Composite live feed + trail**

5. `Composite TOP` → rename **`comp_main`**
   - Connect Input 0: **`webcam_in`**  (bottom layer — always live)
   - Connect Input 1: **`level_trail`** (trail on top)
   - **Operation**: `Over` (or `Add` for a glowing look)
   - **Input 1 Opacity**: driven by `spread` CHOP channel (more spread = stronger trail)

**F. Close the loop**

6. **Set Feedback TOP target**:
   - In `feedback_delay` parameters → **TOP** field → type: **`comp_main`**
   - This completes the feedback ring. Each frame `comp_main` renders into itself,
     with the previous composite delayed by one frame through `feedback_delay`.

7. `Null TOP` → rename **`null_out`**
   - Connect: `comp_main → null_out`
   - This is your final output / display node.

---

## 4. Driving parameters from hand data (CHOP exports)

### Method: CHOP Reference expressions

In any TOP parameter field, right-click → **Expression** → use:

```python
op('sel_hands')['spread']        # current spread value
op('sel_hands')['dist']          # raw distance
op('trig_clap')[0]               # clap envelope 0→1
```

### Recommended parameter bindings

| Node | Parameter | Expression |
|---|---|---|
| `xform_trail` | Scale X | `1.0 + op('sel_hands')['spread'] * 0.04` |
| `xform_trail` | Scale Y | `1.0 + op('sel_hands')['spread'] * 0.04` |
| `xform_trail` | Translate X | `(op('sel_hands')['rx'] - op('sel_hands')['lx']) * 0.005` |
| `xform_trail` | Translate Y | `(op('sel_hands')['ly'] - op('sel_hands')['ry']) * 0.005` |
| `xform_trail` | Rotate | `op('sel_hands')['vel'] * 0.5` |
| `level_trail`  | Opacity | `0.75 + op('trig_clap')[0] * 0.22` |
| `comp_main`    | Input 1 Opacity | `op('sel_hands')['spread'] * op('trig_clap')[0]` |

**What this achieves**: before a clap the trail is nearly invisible. The moment a clap
fires, the envelope rises and the trail becomes opaque, then slowly decays as the
envelope releases — exactly the layered stack behaviour in the reference image.

---

## 5. Adding depth layers — Cache TOP variant

For a richer *N-frame* stack (not just one echo):

1. `Cache TOP` → rename **`cache_stack`**
   - Connect: `comp_main → cache_stack`
   - **Cache Size**: 16 (stores 16 historical frames)
   - **Index**: driven by a `Pattern CHOP` (Ramp, 0→15, length 16 samples)

2. `Select TOP` → **`sel_cache_layer`**
   - **Index expression**: `int(op('sel_hands')['spread'] * 15)`
   - Scrubs through the cache based on how far apart the hands are.

3. Replace the `level_trail` input to `comp_main` with `sel_cache_layer`.

**Effect**: as you spread your hands further, you reach deeper into the cache,
revealing older frames — the image stack *stratifies in depth with gesture distance*.

---

## 6. Spatial image placement (hand-anchored textures)

To pin texture layers *to* each hand position:

1. Add two `Transform TOP` nodes: **`xform_left`** and **`xform_right`**
   - Each takes a source texture (e.g. a still image or video clip).
   - `xform_left` Translate X: `op('sel_hands')['lx'] - 0.5`
   - `xform_left` Translate Y: `0.5 - op('sel_hands')['ly']`  ← flip Y axis
   - Same pattern for `xform_right`.

2. `Composite TOP` → **`comp_hands`**
   - Stack: `webcam_in`, `xform_left`, `xform_right`
   - Feed the output into the feedback loop in place of `webcam_in`.

---

## 7. Complete signal flow summary

```
[webcam_in]──────────────────────────────────────────┐
                                                      │
[oscin_hands]→[sel_hands]──────────────────────────→ CHOP expressions
       │
       └→[sel_clap]→[trig_clap]→[math_clap_gain]──→ CHOP expressions

[feedback_delay]─→[xform_trail]─→[level_trail]─────┐
      ↑                                             │
      │                               [webcam_in]──→[comp_main]─→[null_out]
      └──────────────────────────────────────────────┘
                  (Feedback TOP.target = comp_main)
```

---

## 8. Tips & gotchas

- **Feedback TOP cook order**: TouchDesigner evaluates the feedback loop in two
  passes. If your trail flickers or lags by 2 frames, add a `Null TOP` directly
  after `comp_main` and point the Feedback TOP at the Null, not the Composite.

- **Resolution lock**: set all TOPs to the same resolution (1280×720) explicitly.
  Mismatched resolutions break the feedback loop silently.

- **OSC CHOP sample rate**: set the `OSC In CHOP` cook rate to match your project
  FPS (60 Hz recommended) — otherwise CHOP data interpolates incorrectly.

- **Gamma / colour space**: if you see banding in the trail, set all TOPs to
  `32-bit float` pixel format. Feedback loops accumulate rounding error in 8-bit.

- **Master kill switch**: add a `Lag CHOP` after `math_clap_gain` with a long lag
  time (~2 s) — this smooths the feedback gain so the trail doesn't snap off abruptly.
