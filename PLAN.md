# tas-extractor: design plan (Super Mario 64 / N64)

**Goal:** take a gameplay video of Super Mario 64 and produce a Mupen64 `.m64` movie that, replayed from power-on in the emulator, reproduces the video frame for frame.

**Scope for now:** SM64 only (one ROM version per run, US first). CLI first, GUI later. The emulator interface (`m64py/`, built by a separate agent) is a dependency; section 8 lists what this project needs from it.

**Not a goal:** recovering the *original* inputs bit for bit. Many input sequences give the same game state, so the target is *any* input sequence that reproduces the video. The validation metrics (section 10) are built around that.

---

## 0. TL;DR of the key decisions

1. **Search unit = one input poll (one game frame), not one video frame or one VI.** An `.m64` stores one sample per controller poll. SM64 polls once per game frame (30 Hz, 2 VIs), and lag frames stretch a game frame to 3 or more VIs. Every beam node carries its own VI counter, and that counter is how it maps to video time.
2. **Search in "intended input" space, not raw stick space.** Candidates are `(intended yaw, intended magnitude, button set)`. A precomputed inverse table turns them into raw `int8 X/Y` using the camera yaw read from RAM. This takes about 65k raw stick values per frame down to a few dozen candidates, with local refinement.
3. **Replace "evolutionary per frame" with structured candidate generation plus local refinement.** A per-frame GA fitness function is almost flat, because one frame of input barely changes the image. Evolutionary/CMA-style optimisation is kept for **windowed repair** (jointly re-optimising 8–30 frames) when the beam loses sync.
4. **Score with lookahead.** A candidate for poll *t* is scored over the video frames covering the next *k* polls (default k = 4, adaptive up to about 15), rolling forward with a default continuation policy. This handles delayed observability.
5. **Deduplicate the beam by game-state hash.** Two candidates whose gameplay RAM hashes are equal have identical futures, so keep one and prefer the simpler input. Also cap the number of beam entries per *coarse* state bucket (quantised position, action, camera) so near-duplicates can't fill the beam.
6. **Use RAM as a first-class signal.** Stick relevance tests, the camera yaw for the stick transform, state hashing, lag detection and cheap pruning all come from RAM. Pixels are only needed for the final comparison against the video.
7. **Compare images at low resolution in a normalised space**: about 80×60 or 160×120, grayscale plus gradient features, with overlay masks and per-video colour calibration. Lossy video, upscaling and plugin differences all happen at a finer scale than this.
8. **Validate with self-made ground truth first.** Record video from known inputs in *our* m64p setup, recover the inputs, and measure state-equivalence rate and frames to desync. Only after that, try real TASVideos encodes and then console captures.
9. **Milestone 2 is an "oracle" run** that scores the search against ground-truth RAM instead of pixels. It separates "is the search good?" from "is the perception good?".

---

## 1. SM64 input model and search space

### 1.1 Raw N64 input (what the .m64 stores)

Each poll stores 4 bytes per controller:

| byte | contents |
|------|----------|
| 0 | bit0 D-Right, bit1 D-Left, bit2 D-Down, bit3 D-Up, bit4 **Start**, bit5 **Z**, bit6 **B**, bit7 **A** |
| 1 | bit0 **C-Right**, bit1 **C-Left**, bit2 **C-Down**, bit3 **C-Up**, bit4 **R**, bit5 L, bits 6–7 reserved |
| 2 | stick X, `int8` (-128..127) |
| 3 | stick Y, `int8` (-128..127) |

(TASVideos writes this as a big-endian u16 where A = 0x8000 and C-Right = 0x0001. The byte table above is the unambiguous version.)

The raw space per poll is 2^14 button combinations × 65,536 stick values, about 10^9. Exhaustive search is not possible, so the job is to shrink it.

### 1.2 How SM64 turns raw stick into game input (decomp `game_init.c` / `mario.c`)

```
stickX = 0            if |raw| < 8          (deadzone)
       = raw - 6      if raw >=  8          -> 2..121
       = raw + 6      if raw <= -8          -> -122..-2
(same for Y)
mag = sqrt(x²+y²); if mag > 64: scale (x,y) to length 64, mag = 64
intendedMag = (mag/64)² * 64 / 2           -> 0..32   (/8 when squished)
intendedYaw = atan2s(-stickY, stickX) + camera->yaw   (if intendedMag > 0; else faceAngle.y)
buttonPressed = button & (button ^ buttonDown_prev)  (edge detection, so held state matters)
```

What this means for the search:

- **Deadzone:** raw values in `-7..7` on each axis give 0. That is 225 raw values for "neutral", so always use canonical `(0,0)`.
- **Effective stick lattice:** there are 242 distinct values per axis, so about 58.5k effective pairs. Inside the radius-64 circle there are about 12k distinct vectors. Outside it, everything collapses to magnitude 64, and only the angle matters, quantised by `atan2s`'s lookup table (a few thousand distinct angles). In total there are **on the order of 2×10^4 distinct (yaw, mag) outcomes**.
- **Camera-relative:** the same raw stick means a different world direction whenever the camera yaw changes. So candidates are generated as **intended world yaw** (s16) plus **intendedMag**, and turned into raw with the camera yaw read from RAM *for that node, at that frame*.
- **Yaw resolution that matters:** a lot of movement code works on `angle >> 4` (sin/cos tables with 4096 entries), and Mario turns toward intendedYaw with a capped rate. Searching intended yaw at 16-unit steps (4096 buckets) is lossless for most actions, and coarse-to-fine search (section 5.3) reaches that resolution in about 12 evaluations.
- **Magnitude:** most actions care about a handful of levels: 0, small (walk/tiptoe), and full (32). Default magnitude candidates are {0, full}, with {8, 16, 24} tried when the lookahead score is ambiguous. Refine only when speed error suggests it.
- **Inverse table:** precompute, for every effective stick vector, `(atan2s(-y,x), intendedMag)`. For each (yaw bucket, mag level), store the raw `(X,Y)` that hits it most exactly, with ties broken toward the smallest |raw| as the canonical choice. The table is a few MB and is built once by a small numpy port of `atan2s` plus the arctan table from the decomp.

### 1.3 Which buttons matter

| Button | SM64 role | Search treatment |
|--------|-----------|------------------|
| A | jump, and holding it changes jump height / swim | **always a candidate**; track both *edge* and *hold* |
| B | punch, kick, dive, grab, throw | candidate |
| Z | crouch, ground pound, long jump, BLJ | candidate |
| C-Up/Down/Left/Right | camera rotate / zoom / first person | candidate, but low prior (very visible when used) |
| R | camera mode toggle (Lakitu / Mario cam) | low prior |
| Start | pause / menus / title | low prior, used in menus and for pause buffering |
| L, D-pad | unused in retail gameplay | **fixed to 0** |

The per-poll button choices are expressed relative to the previous poll's held state:

- keep all held buttons (default)
- toggle A
- toggle B
- toggle Z
- A+B / A+Z / B+Z combos, only if the previous step's scoring was ambiguous
- one C button pressed (4 choices)
- R
- Start

That is about 8–12 button variants per node. Because edges need a release, a "press A again" candidate on a frame where A is held means "release now, press next frame". The generator handles that implicitly, because a toggle-off is itself a candidate.

### 1.4 Effective per-poll search size

Button variants (about 10) × (neutral + yaw search ≈ 12–20 evals × 1–2 magnitudes) gives **about 30–60 evaluations per beam node per poll** in the normal case. Two dynamic shortcuts cut this further:

- **Stick-relevance probe.** From the node, step two opposite full-magnitude sticks and compare gameplay-RAM hashes. If they match, the stick has no effect this frame (cutscene, text box, star dance, some airborne or ground-pound phases, etc.). Collapse to `(0,0)` or "same as previous" and skip the yaw search.
- **Button-relevance probe.** Same test for each button variant against "no change". Equal hash means the button is irrelevant this frame, so drop the variant.

This takes 2–10 cheap single-poll steps and removes most of the search on frames where most inputs don't matter.

---

## 2. Timing and alignment

### 2.1 Clocks involved

| Clock | Rate | Notes |
|-------|------|-------|
| VI (vertical interrupt) | ~60 Hz NTSC | `.m64` header "frame count" counts VIs; mupen records video per VI |
| SM64 game frame = input poll | 30 Hz nominal (every 2 VIs) | **lag** makes some game frames 3+ VIs; `.m64` samples = polls |
| Game render | once per game frame | the image shows up on VI output a VI or two later (triple buffering) |
| Video | 60, 30, or variable (VFR) fps | encodes may drop or duplicate frames; console captures drift |

The core rule is that **each beam node tracks `(poll_index, vi_index)` read from the emulator**, and video time is a function of `vi_index`. Lag frames need no special modelling as long as our emulator lags the same way the source did. If the lag differs, the local offset search (2.4) absorbs it.

### 2.2 Mapping video frames to VIs

The model is `vi(video_frame k) = vi0 + (t_k − t0) · R_vi`. Here `t_k` is the frame's presentation timestamp, which is always read from the container (PyAV). Frame index is not used, which handles variable frame rate. `R_vi` defaults to 60.

- **Emulator encodes at 60 fps** (the typical TASVideos / mupen AVI): 1 video frame = 1 VI. Only the offset `vi0` is unknown.
- **30 fps encodes:** 1 video frame = 2 VIs. The phase (odd or even VI) is unknown and is estimated along with `vi0`. Because SM64 renders every 2 VIs, a 30 fps capture of the wrong phase can still be fine or can be shifted by one game frame. Test both phases and keep the better one.
- **Dropped or duplicated frames:** preprocessing flags frames that are exact or near duplicates of the previous frame. Duplicates contribute to the score with a lower weight, never double.
- **Console captures:** allow slow drift of `R_vi` (fit piecewise-linearly during the run) and a ±1 VI local jitter search.

The emulator's output for VI `v` is compared with the video frame whose mapped VI is nearest `v`. Emulator frames without a video frame (for example the odd VIs at 30 fps) are simply not scored.

### 2.3 Start point and initial state

**v1 supports power-on starts only** (`.m64` start type 2, clean EEPROM). This matches how SM64 TASes are made, and it removes the need to recreate hidden state such as RNG, timers or the save file.

- **Sync point detection:** in the video, find the first non-black frame, which should be the Nintendo / Mario-head intro. Render the first ~600 VIs from power-on in the emulator (inputs don't matter before the title screen) and do a 1-D cross-correlation over `vi0` using the low-res metric. That gives `vi0` (and phase, at 30 fps) to ±0 VI when the video starts at or before the intro.
- **Video that starts later** (for example cut to file select or to gameplay): the user passes `--video-start-vi` or a savestate plus a matching video frame. Supporting `.m64` start type 1 (from snapshot) is **milestone 8, not v1**. It needs a savestate that exactly matches the video's hidden state, which is only realistic for footage the user made themselves.
- Many frames before the title screen accept no input. The relevance probes collapse them to neutral automatically, so the search runs through them almost for free.

### 2.4 Local offset search (robustness)

Each node keeps a small offset `δ ∈ {−1, 0, +1}` VI relative to the global mapping. It may change by at most 1 per N frames (default 60) and pays a penalty when it does. This is cheap (just re-index already rendered frames) and absorbs lag differences between the source emulator or console and ours. A persistent drift (|δ| pinned at the limit) is reported as "lag model mismatch".

---

## 3. Frame comparison

### 3.1 Calibration (once per video, `tasx calibrate`)

1. **Crop:** detect the active picture area (black borders, pillarbox for 16:9, overscan). Auto-detect with the per-pixel temporal variance map, and let the user override via a config rectangle.
2. **Geometry:** the N64 framebuffer is 320×240 for SM64. Estimate an affine transform (scale + offset, and non-square pixels for 4:3 stretched to 16:9) between the video crop and the emulator frame. Do this on synced intro frames with ECC (`cv2.findTransformECC`), or with keypoints if the first frames are too flat.
3. **Colour:** fit per-channel gain/offset (or a small 3×3 matrix plus offset) between video and emulator on the synced frames. This covers limited vs full range YUV, gamma, and plugin differences.
4. **Overlay masks:** input displays, timers, webcams, watermarks. Auto-propose them from areas where video and emulator disagree consistently across the synced frames, and let the user confirm. **The SM64 HUD is not masked**: the emulator draws it too, and it's useful (coins, lives, power meter, camera icon from C/R presses).
5. Result: `calibration.toml` (crop, transform, colour model, masks, `vi0`, phase, fps model).

### 3.2 Preprocessing (both sides, identical pipeline)

- Video: decode → crop → warp to 320×240 → colour-correct → then the shared pipeline.
- Emulator: framebuffer (320×240 or plugin resolution, then resized) → shared pipeline.
- Shared: convert to float, **downscale with area averaging to two scales, 160×120 and 80×60**, compute grayscale plus Sobel gradient magnitude, and apply the mask.
- Video-side features are computed once and cached (`video_cache.npz` / memory-mapped `.npy`, about 20 KB per frame at 80×60 × a few channels).

Compression artefacts, upscaling filters and plugin rasterisation differences are high-frequency and mostly disappear at 80×60. Camera and Mario-position differences are low-frequency and survive. That asymmetry is why low resolution works here.

### 3.3 Metrics (recommendation, in cost order)

| metric | cost at 80×60 | role |
|--------|---------------|------|
| masked MSE on normalised gray (mean/std normalised per frame) | ~5 µs | primary, cheap |
| masked MSE on gradient magnitude | ~10 µs | robust to colour/lighting differences |
| SSIM at 160×120 | ~0.3 ms | tie-breaker between top candidates |
| HUD digit match (templates rendered from the emulator itself) | ~20 µs | strong discrete signal: coin, star and life changes |
| (optional, later) learned embedding distance | ~ms on GPU | only if the above prove insufficient on real footage |

The default frame distance is `D = 0.5·MSE_gray + 0.5·MSE_grad` at 80×60, with SSIM@160×120 used only for re-ranking the final top 2×beam. Image-comparison cost is negligible next to emulation (section 7), so there's no reason to use anything fancier in the hot path.

### 3.4 RAM-derived signals

Nothing in RAM can be *read from the video*, but RAM helps in three ways:

1. **Search structure:** camera yaw for the stick transform, relevance probes, state hashing, lag detection, and the action ID for context-dependent candidate priors (for example, don't try A presses mid ground-pound unless the score is ambiguous).
2. **Cheap pre-filter:** project Mario's world position (from RAM) through the camera (position/focus/FOV from RAM) to a screen position. Compare it with a Mario-position track estimated from the video (colour and motion blob tracking, milestone 6). This lets candidates be pruned *without rendering*, which matters if rendering turns out to be the bottleneck.
3. **Stick priors:** the displacement between frames of the best node's Mario, compared with the video's apparent motion, gives a rough intended yaw. Use it to order the yaw search so good candidates come first. It is a prior, never a hard constraint.

RAM addresses (US, **to verify against the decomp symbol map before use**, and the version is chosen from the ROM header):

- `gMarioStates` ≈ `0x8033B170` (action +0x0C, intendedMag +0x20, intendedYaw +0x24, faceAngle +0x2C, pos +0x3C, vel +0x48, forwardVel +0x54)
- `gGlobalTimer` ≈ `0x8032D5D4`
- RNG `gRandomSeed16` ≈ `0x8038EEE0`
- camera structs / `gLakituState`: from the symbol map

Keep them all in `tasx/game/sm64/ram_<version>.toml` and never hard-code them in logic. Remember that m64p keeps RDRAM as host-endian 32-bit words, so on a little-endian host byte reads need `addr ^ 3` and halfword reads need `addr ^ 2` (section 8).

### 3.5 Delayed observability

An input at poll *t* affects the rendered image one or two VIs later at the earliest, and often *much* later:

- stick during a turn: facing changes at a capped rate, so position differences appear over several frames
- A held vs released: affects jump apex frames later
- C-button: the camera moves over several frames
- some inputs only change hidden state (for example the A-press buffer, or `buttonDown`, which affects the next frame's edge)

This is handled by **lookahead scoring plus beam diversity**, not single-frame scoring (section 5.4).

---

## 4. Critique of the proposed approach (evolutionary per frame + global beam of 100)

The overall shape (beam search over input sequences, scored by rendering and comparing with video) is right. The details fail in predictable ways:

| Problem | Why it hurts | Fix |
|---------|--------------|-----|
| **Flat, noisy per-frame fitness** | Most inputs make no visible difference one frame later, so a GA sees a plateau. Evolution then burns evaluations on equivalent candidates. | Structured candidates + relevance probes + lookahead scoring. Keep evolution for windowed repair. |
| **Beam collapse to duplicates** | 100 slots fill with inputs that produce *identical* states (deadzone variants, irrelevant buttons) or near-identical ones (sub-pixel float differences). The real alternatives get pushed out. | Exact dedup by gameplay-RAM hash, plus a diversity cap per coarse state bucket. |
| **Delayed effects** | A wrong input at *t* looks as good as the right one until *t+5*, by which time it may have been pruned or promoted. | Score over a lookahead window. Keep diverse hidden-state variants alive (hash-distinct). Allow backtracking. |
| **Camera changes / cuts** | Lakitu motion, camera-mode switches, door and level transitions and star-select screens give huge pixel errors unrelated to the current input. | Normalise scores within each beam step (rank, not absolute). Detect scene cuts from the video and re-sync alignment at cuts. Treat C/R inputs as first-class candidates, since they explain camera changes. |
| **Inputs with no visible effect** | Textboxes, fades, star dance, pause. | Relevance probes collapse them to a canonical input. The hash dedup keeps the beam at size 1 for free. |
| **RNG / hidden state** | Two candidates look the same but differ in RNG call count or object state, and diverge seconds later (e.g., an enemy's behaviour). | Hash-distinct states stay in the beam as separate entries. A **desync detector** triggers backtracking with a wider beam and a longer window. |
| **Sub-pixel precision tricks** (BLJ speed, clips, precise walls) | Pixel scoring can't tell float differences apart until the outcome shows up. | Diversity buckets keep several speed/position variants. Windowed repair (CMA/GA over the last 10–30 frames) runs when a later divergence appears. |
| **Comparing nodes at different VI counts** | Lag makes nodes at the same poll index sit at different video times, so cumulative scores aren't comparable. | Score per *video frame covered*, normalise by frames covered, and advance nodes to a common VI horizon (section 5.2). |
| **Beam of 100 is expensive and arbitrary** | 100 × a full GA per frame is roughly 10^4 emulator evaluations per poll, which is hours per minute of video. | **Adaptive beam**: 8–32 nominal after dedup, widening to 100–200 only when ambiguous or during recovery. |

---

## 5. Search algorithm (recommended design)

### 5.1 Node

```
Node {
  parent: NodeRef, input: RawInput (4 bytes), canonical_intent: (yaw, mag, buttons)
  poll_index, vi_index, delta_vi
  state: SavestateHandle | None      # lazily materialised (see 5.6)
  ram_hash: u64, coarse_bucket: tuple
  score_cum: float, frames_scored: int, score_recent: deque
}
```

The input history is a parent-pointer tree, so storage is shared, and it is garbage-collected when branches die.

### 5.2 Main loop

```
beam = [root at power-on synced to vi0]
while not end_of_video:
    target_vi = min(node.vi_index for node in beam) + 2   # advance on a common VI horizon
    children = []
    for node in beam (parallel across workers):
        if node.vi_index >= target_vi: children.append(node); continue   # lag-ahead node waits
        for cand in generate_candidates(node):                            # 5.3
            child = step(node, cand)                                      # 1 poll
            if child.ram_hash in seen: merge (keep better / simpler); continue
            child.score = lookahead_score(child)                          # 5.4
            children.append(child)
    beam = select(children)            # rank by windowed score, dedup, diversity caps, adaptive width (5.5)
    commit_prefix_if_all_agree(beam)   # inputs shared by all beam nodes are final (checkpoint)
    if desync_detected(beam): backtrack_and_repair()                      # 5.7
```

### 5.3 Candidate generation (per node)

1. **Relevance probes** (section 1.4) decide which dimensions are active.
2. **Button variants** (section 1.3) with priors that depend on the current action (for example, Z is likely before a long jump or BLJ, and A is likely during walking).
3. **Stick** (if relevant):
   - Always include: "same raw as previous", "same *intended world yaw* as previous", which differs from the raw stick when the camera rotated, and neutral.
   - A coarse ring of 8 intended yaws at full magnitude, ordered by the motion prior.
   - Refine the best 1–2 by bisection in yaw: ±1024, ±512, … down to ±16 units, which is about 7 steps each. Each step uses the lookahead score.
   - Magnitude sweep {8, 16, 24} only for the best yaw, and only if speed-dependent error remains.
4. **Crossover with siblings (cheap GA flavour):** take the best stick of one sibling with the best button set of another. This costs 1–3 extra evaluations.

The typical cost is 15–40 evaluations per node, and 3–5 when most dimensions are irrelevant.

### 5.4 Lookahead scoring

- For a candidate at poll *t*, continue for *k* more polls with a **continuation policy**: repeat the same *intended world yaw* and magnitude, and keep buttons held, except release A after its natural jump-hold length. Score every video frame covered in `[vi(t)+1, vi(t+k)+latency]`.
- Weight near frames lower than later ones, because the input's effect grows over time. The window score is the weighted mean of `D`.
- `k` adapts. It starts at 4 polls (8 VIs). It is doubled up to 16 when the top-2 candidates' scores are within noise, which is measured from the variance of D between duplicate video frames.
- The lookahead states are thrown away. Only the one-poll child is kept (lazily, section 5.6).

### 5.5 Selection

- Rank by `score_cum_windowed` (score over the last W = 60 VIs plus a decayed long-term term), always compared at the same VI horizon.
- **Exact dedup** by gameplay-RAM hash. The hash covers the game's `.data`/`.bss` plus the object pool and the controller `buttonDown` field. It excludes framebuffers, the z-buffer, gfx/display-list pools, audio buffers, and the raw stick copies (`rawStickX/Y`, `stickX/Y`, `stickMag`, the OSContPad buffer), since those are recomputed every frame. The exact exclusion list is found empirically in milestone 1 by diffing RAM between runs whose only difference is irrelevant input.
- **Diversity cap:** at most `m` (default 3) nodes per coarse bucket. A bucket is `(action, pos quantised to 4 units, forwardVel quantised to 1, camera yaw >> 8, area/level)`.
- **Adaptive width:** keep every node within `score_best + τ` (τ from the noise estimate), with a minimum of 8 and a maximum of 100 (200 during recovery). On clean segments the beam often collapses to 1–4 nodes, and that is where most of the speed comes from.
- **Tie-break toward simpler inputs**: fewer button changes, stick closer to the previous input, canonical raw values. This keeps the output TAS readable and editable.

### 5.6 State storage (lazy materialisation)

Saving state for every candidate wastes time. Instead:

- Evaluate each candidate with: load parent state → step 1 poll → read hash → lookahead → score. Only `(parent, input, hash, score)` is recorded.
- After selection, **re-materialise only the survivors**: load parent → step → savestate. That is about 1 extra poll per survivor, which is far cheaper than a save per candidate.
- Bonus: an in-process "current state" cache. If the next candidate has the same parent, skip the reload when the emulator is already at the parent state. That doesn't happen after a lookahead, so the saving is small, but it's free for the relevance probes when the interface supports undo-last-step.

### 5.7 Desync detection and repair

- **Desync:** the best node's recent windowed score is above threshold `θ`, calibrated as the 99th percentile of D on correctly synced frames in the validation set. It triggers if this lasts for more than N VIs (default 10).
- **Repair level 1:** backtrack to the last good checkpoint (the point where the score was last healthy, minus 30 polls), re-run with beam ×4 and lookahead ×2.
- **Repair level 2:** windowed optimisation. Pick the best trajectory and treat the last `L` (10–30) polls' intended inputs as a vector, then optimise it with CMA-ES over (yaw, mag) plus discrete mutations over buttons. The fitness is the total score over the window plus the next 30 VIs. This is where "evolutionary" belongs.
- **Repair level 3:** stop and write `partial.m64`, the report, and the frame index. A human can fix it in the future GUI, or supply a hint file (`hints.toml`: "A pressed around VI 1234", "C-left at 5000").

---

## 6. Things the design deliberately postpones

- Non-US SM64 versions (JP / EU / Shindou): the RAM maps and lag behaviour differ. The architecture is version-parametric, but only US gets tested first.
- Videos starting mid-game (start type 1) and console captures, where lag differs from emulation.
- A GUI (a review / hint editor is the most useful form: a timeline of score, side-by-side video vs emulator, click to add hints).
- Using a decomp-built SM64 library for RAM-only simulation. This is the big potential speed-up, a 100× faster step with no rendering (the approach of wafel / libsm64-style bruteforcers). It needs a bit-accurate build per version and only helps the RAM side, so treat it as an optional backend behind the same interface after the Mupen path works.

---

## 7. Performance

### 7.1 Cost model (estimates, to be measured in milestone 0)

| operation | estimate | notes |
|-----------|----------|-------|
| emulate 1 VI, dynarec, no frame limiter | 0.3–1 ms | about 1,000–3,000 VI/s headless on a modern CPU |
| render + framebuffer readback per scored VI | 0.5–2 ms | GLideN64 offscreen with glReadPixels; or read RDRAM framebuffer with angrylion-rdp-plus (slower render, but no GPU context and deterministic) |
| savestate save/load **in memory** | 2–5 ms | about 8 MB RDRAM + regs. **Through zip files on disk: 20–50 ms, so never do that in the hot loop** |
| RAM hash (xxh3 over ~1–2 MB of selected regions) | ~0.2 ms | |
| image metric at 80×60 | < 0.05 ms | negligible |

**One candidate evaluation** (load + 1 poll + lookahead of 4 polls ≈ 10 VIs + ~5 scored renders): about **10–15 ms**, so about 70–100 evaluations/s per process.

### 7.2 Throughput estimate

| configuration | evals per poll | 1 min of video = 1,800 polls |
|---------------|----------------|------------------------------|
| naive: beam 100 × GA 200 | 20,000 | ~100 CPU-hours → ~8 h on 12 cores |
| proposed, clean segment: beam ~4 × ~25 | ~100 | ~0.5 CPU-h → **~3 min on 12 cores** |
| proposed, ambiguous: beam 32 × 40 | ~1,300 | ~6 CPU-h → ~30 min on 12 cores |
| realistic mix (80% clean, 20% ambiguous, plus repairs) | | **~10–20 min wall per minute of video on 12 cores** |

A 1-star or 16-star TAS is on the order of hours of compute. A 120-star TAS (about 1.5 h of video) is days, which is fine for a batch tool with checkpoints.

### 7.3 Parallelism

- **One emulator per process** (m64p core is a global singleton; GL contexts aren't thread-safe). Use `multiprocessing` with a spawn context, and one worker per physical core.
- **Node affinity:** each surviving node's savestate lives in the worker that created it. The coordinator only sees `(node id, hash, score, bucket)`. Candidates of a node go to its owning worker. Rebalance by moving savestate blobs through `multiprocessing.shared_memory`, where one 8 MB copy costs about 1 ms, only when a worker's load is uneven.
- Within a node's candidates, work is embarrassingly parallel if the parent state is replicated to k workers. Do that only when the beam is narrower than the worker count, which is the common clean-segment case.
- Optionally, workers built with a dummy video plugin (fast, RAM-only) can handle relevance probes and hashing, with render workers used only for scoring. Decide after milestone 0 measurements.
- `fork()` copy-on-write snapshots are a possible trick with a software renderer (no GL). Not planned; mentioned only in case savestates turn out to be the bottleneck.

---

## 8. Required emulator interface (`m64py`), to reconcile with the other agent

This project needs these capabilities. Names are suggestions; semantics are what matters.

```python
class Emulator:
    # lifecycle
    def __init__(self, core_lib: Path, plugins: PluginSet, config: dict, headless: bool = True): ...
    def load_rom(self, rom_path: Path) -> RomInfo            # name(20), crc1/crc2, country code, md5 -> used for .m64 header + version detection
    def reset(self, hard: bool = True) -> None                  # power-on state, clean EEPROM (configurable save dir / in-memory)
    def close(self) -> None

    # input: the emulator asks for input when the GAME POLLS the controller
    def set_input(self, port: int, raw: bytes | int) -> None    # 4 bytes, .m64 layout; used for the next poll(s)
    def advance_poll(self) -> StepInfo                          # run until the next controller poll has consumed the input and the game frame ends
    def advance_vi(self, n: int = 1) -> StepInfo                # run n VIs (inputs consumed by any poll inside)
    #   StepInfo = (vi_count, poll_count, polled_this_step: bool, lag: bool)

    # counters (must be exact and survive state load)
    vi_count: int; poll_count: int

    # state
    def save_state(self) -> StateBlob                            # IN MEMORY, synchronous; must be complete on return
    def load_state(self, blob: StateBlob) -> None                # synchronous; counters restored too
    #   plus: blob serialisable to bytes (for shared memory / checkpoints)

    # memory
    def read_rdram(self, addr: int, size: int) -> bytes          # virtual 0x80xxxxxx or physical; returns BIG-ENDIAN N64 byte order
    def rdram_view(self) -> memoryview                           # zero-copy view of raw RDRAM (host-endian words) for fast hashing
    def write_rdram(self, addr: int, data: bytes) -> None        # debugging / hint injection only

    # video
    def get_frame(self) -> np.ndarray                            # HxWx3 uint8 of the *last displayed* VI image; resolution is reported
    def set_render_enabled(self, on: bool) -> None               # optional: skip rendering during lookahead VIs that are not scored

    # movies
    def write_m64(self, path, inputs: list[bytes], rom: RomInfo, start="power_on", author="", description="") -> None
    def read_m64(self, path) -> Movie                            # for validation (replaying known TASes)
```

Hard requirements and gotchas the implementer should confirm:

1. **Poll-driven input.** The input plugin (or core input callback) must pull from `set_input` *at poll time*, and `advance_poll` must stop at a well-defined point after the poll, not at an arbitrary VI. Lag frames (VIs with no poll) must be reported. This is what makes the `.m64` written by us replay identically in Mupen.
2. **Synchronous, in-memory savestates.** Upstream m64p queues `M64CMD_STATE_SAVE/LOAD` and runs them at the next VI, through files. We need them to finish before the call returns, with no disk and no compression. If that needs a small core patch or `/dev/shm`, document the cost.
3. **Determinism:** identical `(state, inputs)` must give identical RAM and framebuffer, across processes and runs. Fix `CountPerOp`, disable anything time-based (RTC, frame limiter, audio sync), and use the same core and plugins everywhere. Milestone 0 tests this.
4. **Framebuffer after load_state:** HLE plugins don't restore their framebuffer contents from a savestate. `get_frame()` must be valid only after at least one full rendered game frame since the load, and the API should raise or flag otherwise.
5. **Endianness:** m64p stores RDRAM as native-endian 32-bit words. `read_rdram` should hide that; `rdram_view` exposes raw words for hashing, which is fine because it's consistent.
6. **Headless** (no window) rendering path, and several instances in separate processes at the same time.
7. **.m64 writing:** see the format in section 9.2. It is simple enough to live in this project (`tasx/io/m64.py`) if the other agent doesn't provide it. Whichever side owns it, keep only one implementation.

---

## 9. Architecture

### 9.1 Modules

```
tasx/
  cli.py                  # entry points (typer/argparse)
  config.py               # project config (TOML) + defaults
  video/
    reader.py             # PyAV decode, pts, frame iterator, duplicate detection
    features.py           # crop/warp/colour/mask -> multi-scale gray+grad features; cache
    scenecut.py           # cut / fade / black detection
  align/
    calibrate.py          # crop, affine (ECC), colour fit, masks, vi0 + phase search
    timemap.py            # video pts <-> VI mapping, drift model, local delta
  game/sm64/
    versions.py           # ROM header -> version -> RAM map
    ram_us.toml           # addresses (verified against decomp map)
    stick.py              # SM64 stick transform, atan2s port, inverse table (yaw,mag)->raw
    state.py              # read MarioState/camera; gameplay hash regions; coarse bucket
    priors.py             # action-dependent button/stick priors, continuation policy
    hud.py                # HUD digit templates (rendered from emulator), reader
  score/
    metrics.py            # MSE gray/grad, SSIM, masks, noise model
    window.py             # lookahead window scoring, weighting
  search/
    node.py               # node tree, GC
    candidates.py         # relevance probes, button variants, yaw bisection
    beam.py               # main loop, selection, dedup, diversity, adaptive width
    repair.py             # backtracking, windowed CMA-ES/GA
  workers/
    pool.py               # process pool with node affinity, shared-memory state transfer
    worker.py             # owns one m64py.Emulator
  io/
    m64.py                # read/write (if not provided by m64py)
    checkpoint.py         # save/restore run state
    report.py             # HTML/PNG report: score timeline, side-by-side frames
  validate/
    groundtruth.py        # replay known .m64 -> lossless video + RAM trace
    evaluate.py           # compare recovered vs ground truth
```

### 9.2 File formats

**`.m64` (output):** 1024-byte header followed by 4 bytes per poll per controller.

| offset | size | field | value we write |
|--------|------|-------|----------------|
| 0x000 | 4 | signature | `4D 36 34 1A` ("M64\x1A") |
| 0x004 | u32 | version | 3 |
| 0x008 | u32 | UID | Unix time at creation |
| 0x00C | u32 | VI count | final `vi_count` |
| 0x010 | u32 | rerecord count | number of evaluations (fun fact / honest) or 0 |
| 0x014 | u8 | VIs per second | 60 (NTSC) |
| 0x015 | u8 | controllers | 1 |
| 0x016 | u8 | extended version | 0 |
| 0x017 | u8 | extended flags | 0 |
| 0x018 | u32 | input sample count | number of polls |
| 0x01C | u16 | start type | 2 = power-on (1 = snapshot, 4 = EEPROM, later) |
| 0x01E | u16 | reserved | 0 |
| 0x020 | u32 | controller flags | 0x1 (controller 1 present, no pak) |
| 0x024 | 32 | extended data | 0 |
| 0x044 | 128 | reserved | 0 |
| 0x0C4 | 32 | ROM internal name | from ROM header 0x20 |
| 0x0E4 | u32 | ROM CRC | CRC1 from ROM header 0x10 |
| 0x0E8 | u16 | country code | from ROM header 0x3E |
| 0x0EA | 56 | reserved | 0 |
| 0x122/0x162/0x1A2/0x1E2 | 64 each | video/sound/input/RSP plugin names | as used |
| 0x222 | 222 | author (UTF-8) | user / "tas-extractor" |
| 0x300 | 256 | description (UTF-8) | source video name + tool version |
| 0x400 | 4·N | input samples | section 1.1 layout |

All integers are little-endian.

**Project directory** (`tasx init` creates it):

```
myrun.tasx/
  project.toml           # rom path, video path, version, search params
  calibration.toml       # crop/transform/colour/masks/time map
  cache/video_feat.npy   # memory-mapped per-frame features (+ index.json)
  checkpoints/
    ckpt_000123.bin      # beam: node tree (inputs + scores + hashes) since last anchor
    anchor_000100.st     # savestate of the committed prefix every ~300 polls
  committed.m64          # all inputs agreed on by the whole beam so far (always valid)
  log.jsonl              # per-step: vi, beam size, best score, desync flags, timings
  hints.toml             # optional user hints
  out/result.m64, out/report.html
```

### 9.3 Checkpointing and resume

- **Committed prefix:** once every beam node shares a prefix, it is final. Append it to `committed.m64` and every ~300 polls save an anchor savestate.
- A checkpoint (every N minutes or steps, written atomically via tmp file + rename) stores the node tree *from the latest anchor*: inputs, scores, hashes. No savestates, because they're big.
- **Resume:** load the anchor and replay each beam node's inputs, which costs polls since the anchor × beam width and takes seconds. Then verify that the hashes match the checkpoint, which also acts as a determinism check.

### 9.4 CLI

```
tasx init      --rom SM64.z64 --video run.mp4 -o myrun.tasx
tasx calibrate myrun.tasx [--crop x,y,w,h] [--mask x,y,w,h ...] [--video-start-vi N] [--show]
tasx extract   myrun.tasx [--workers 12] [--beam-min 8 --beam-max 100] [--lookahead 4]
                          [--until-vi N] [--resume]
tasx verify    myrun.tasx out/result.m64          # replay, per-frame error, desync points -> report.html
tasx render    out/result.m64 --rom SM64.z64 --side-by-side run.mp4 -o compare.mp4
tasx groundtruth known.m64 --rom SM64.z64 -o gt/  # lossless video + RAM trace (validation)
tasx evaluate  myrun.tasx --groundtruth gt/        # metrics of section 10
tasx bench     --rom SM64.z64                      # milestone-0 benchmarks & determinism test
```

Ctrl-C always writes a checkpoint. Progress output shows `vi / total`, current beam width, a sparkline of the recent score, and an ETA.

---

## 10. Validation strategy

### 10.1 Ground-truth generation

Build a small corpus of **self-consistent** ground truth in *our* m64p configuration:

1. **Synthetic inputs:** scripted input sequences from power-on to a few seconds into Bob-omb Battlefield: walking in circles, jumps, long jumps, C-camera turns, a punch, a pause. These are short and cover each mechanic.
2. **Real TAS inputs:** existing SM64 `.m64` files that the user supplies or downloads from TASVideos themselves. Caveat: most SM64 TASes were made on Mupen64-rr (mupen 0.5 based) and **may desync on m64p** because of lag and timing differences. Only use the synced prefix as ground truth, checking it visually and by star-grab timing. Replaying in our emulator produces the *actual* ground truth (video plus RAM trace), whatever the original was.
3. Record from our emulator: lossless 60 fps frames plus RAM trace per poll (Mario state, camera, hash).

### 10.2 Degradation ladder (every rung must pass before the next)

1. lossless, 60 fps, native 320×240, same plugin
2. 30 fps (both phases)
3. H.264 at typical YouTube bitrates (CRF 23 / 28), yuv420p
4. upscaled to 1440×1080 / pillarboxed 1920×1080, then re-encoded
5. different video plugin (GLideN64 vs angrylion vs Rice) between source and search
6. overlays (input display, timer) + a couple of dropped/duplicated frames
7. real TASVideos encodes (source emulator differs, so lag may differ)
8. console capture (stretch goal)

### 10.3 Metrics

Exact raw-input match is **not** the goal, because equivalent inputs abound. Measure:

- **State-equivalence rate:** the fraction of polls where the recovered trajectory's gameplay-RAM hash equals the ground truth's. This is the primary metric.
- **Frames to first desync** and the number of repairs needed.
- **Trajectory error:** Mario position/speed/action error over time, and the camera yaw error.
- **Video error:** per-frame D between the replayed `.m64` and the source video. This is the only metric available when there's no ground truth.
- **Effective-input accuracy:** the match rate of (button edges that change state) and the (intended yaw >> 4, mag level) on frames where the stick is relevant.
- **Cost:** evaluations per poll, wall time per minute of video, beam width distribution.
- **End-to-end test:** the output `.m64` replays in stock m64p (and ideally Mupen64-rr) and reproduces the video.

### 10.4 Oracle experiments (isolate failure causes)

- **Oracle-RAM scorer:** score = distance to the ground-truth RAM trace (position, action, camera). If the search fails even with this scorer, the problem is the search, not the perception.
- **Oracle-alignment:** give the true `vi0`/phase and crop, and test only the scorer.
- **Perturbation test:** how many frames until a single wrong input is detectable, per input type. This tunes the lookahead lengths.

---

## 11. Milestones (ordered, incremental)

| # | milestone | deliverable / exit criterion |
|---|-----------|------------------------------|
| **M0** | **Emulator contract + benchmark** (with the m64py agent) | `tasx bench`: VI/s, state save/load ms, frame readback ms, determinism (same inputs → same hash, 1000× across 4 processes), poll/lag reporting correct. **Decide the renderer** (GLideN64 vs angrylion) from the numbers. |
| **M1** | **Ground truth + m64 I/O + SM64 basics** | m64 read/write round-trips. `tasx groundtruth` produces video and RAM trace. RAM map verified for US. Stick transform + inverse table unit-tested against in-game `intendedYaw`/`intendedMag` read from RAM. Gameplay-hash exclusion list found empirically. |
| **M2** | **PoC search with the oracle-RAM scorer** | Recover 10 s of synthetic ground truth (Bob-omb start) with ≥ 99% state-equivalence. Validates candidates, probes, dedup, lookahead and beam without any video. |
| **M3** | **Pixel scorer, ideal video** | Same clip, scored against lossless native frames with known alignment. ≥ 95% state-equivalence and no unrecoverable desync. |
| **M4** | **Calibration + time alignment** | Automatic crop / scale / colour / `vi0` / phase on ladder rungs 2–4. The M3 clip passes from a 30 fps H.264 upscaled encode. |
| **M5** | **Robustness** | Desync detection, backtracking, windowed CMA-ES repair, scene cuts, overlays, local `δ`. 1–2 minute clips including a level entry and a star grab. |
| **M6** | **Speed** | Process pool with node affinity, lazy materialisation, adaptive beam, optional RAM-only workers, Mario-position prior from video. Target ≤ 20 min per minute of video on 12 cores. |
| **M7** | **Real footage** | TASVideos encodes (rung 7). Produce `verify` reports and a list of failure modes. Hint file support. |
| **M8** | **Extensions** | Start from savestate (m64 start type 1), JP / Shindou versions, console captures, decomp-library RAM backend, GUI review / hint editor. |

M0–M2 are the proof of concept. If M2 fails even with a perfect oracle, the problem is in the input model or search, and it has to be fixed before any image work.

---

## 12. Risks and open questions

1. **Emulator mismatch with source videos.** Mupen64-rr vs m64p lag and timing differences mean a video from another emulator may not be exactly reproducible. We can still reproduce the *visuals*, but a lag mismatch may force "different" inputs or make sync impossible in rare spots. It's worth checking how often real SM64 TAS `.m64` files desync on m64p.
2. **Plugin visual differences** (fog, texture filtering, framebuffer effects such as the pause-screen blur and the painting ripples). Low-res features should absorb most of this. Frames with framebuffer effects may need lower weights.
3. **Savestate speed in m64p.** If synchronous in-memory states can't be made fast (under 5 ms), the whole budget shifts. The mitigation is the decomp-library backend for RAM-level search.
4. **Hidden-state divergence over long horizons** (RNG-dependent enemies, object slots). Hash-distinct beam entries plus repair should cope, but a divergence that becomes visible more than 30 frames later is the hardest case.
5. **Console footage:** real hardware lag differs from any emulator. Out of scope until M8.
