# tas-extractor

Recover a Super Mario 64 input movie (`.m64`) from gameplay, by searching over
inputs in an emulator and comparing the result with the target. See `PLAN.md`
for the design and `task.md` for the original brief.

* `pym64/`: Python interface to a patched Mupen64Plus (headless, in-memory
  savestates, per-poll input). It has its own README.
* `tasx/`: the extractor. It is currently a **proof of concept** covering
  PLAN.md milestones M1–M2 (ground truth, SM64 input model, beam search scored
  against ground-truth RAM), with a pixel scorer for M3.

## Setup

```sh
pym64/scripts/build_mupen64plus.sh              # once: patched core + plugins
.venv/bin/pip install -e 'pym64[test,fast]' -e '.[video,dev]'
export SM64_ROM="/path/to/Super Mario 64 (USA).z64"
```

## Static analysis (run before tests and searches)

Two checks, configured once in the root `pyproject.toml` for both `tasx/` and
`pym64/`. Both must pass before you run the tests or start a search:

```sh
.venv/bin/ruff check          # lint: pyflakes, pycodestyle, bugbear
.venv/bin/mypy                # types: tasx/ and pym64/src/pym64
.venv/bin/python -m pytest tests -q && .venv/bin/python -m pytest pym64/tests -q
```

"Clean" means `ruff` prints *All checks passed!* and `mypy` prints *Success:
no issues found*. Both exit 0, so they work as a gate in scripts or CI. Run
the two pytest directories as separate commands (see "Testing note" below).

About the configuration:
- **ruff** checks correctness rules only: pyflakes (`F`), pycodestyle errors
  and warnings (`E`, `W`) and bugbear (`B`), with 120-column lines.
  - Style-only families (import order, annotation modernisation) are off.
    They would rewrite hundreds of lines against the codebase's own style.
  - `B905` (`zip()` without `strict=`) is off, since many zips here pair
    sequences of different lengths on purpose.
  - The project config overrides any user-level ruff config;
    `ruff check --show-settings FILE` shows which one applies.
- **mypy** targets Python 3.12. The project declares 3.10+ but has only ever
  run on 3.14, and at a 3.12 target mypy can't flag standard-library APIs
  added in 3.11 or 3.12. It can't target lower, because numpy's own stubs use
  3.12 syntax that mypy can't parse at a lower target.
  - `av`, `cv2` and `xxhash` publish no type stubs, so only those are exempt
    from import checking.
  - Don't silence a finding with a blanket ignore. Fix it, or use a targeted
    `# type: ignore[code]` with a reason.

What the first run found and fixed (115 mypy + 16 ruff findings, now 0).
These bugs were real:
- **`RDRAM.ptr()` could never be called.** `pym64.memory.RDRAM` stored its
  base address in an attribute named `ptr`, which shadowed the method. The
  attribute is now `base_ptr`.
- **Workers crashed on Python 3.10–3.12.** Search workers attached shared
  memory with `SharedMemory(track=False)`, a keyword that only exists from
  3.13, so they raised `TypeError`. Now gated on the version, with the
  resource-tracker fallback on older versions. That fallback is untested:
  only 3.14 is available here.
- **`iter_frames(only=set())`** compared an int with `None`. It now yields
  nothing.
- **`render_run`** raised `int(None)` when no frame was written. It now gives
  a clear error.

Most of the rest were type-precision issues, fixed at the root:
- `SM64.ram` is typed as `RDRAM`.
- Worker context and arena accessors raise a clear error when setup hasn't
  run.
- `Input` has an explicit constructor that accepts `"A|B"`-style strings
  while its field stays a `Button`.
- `Emulator.reset()`/`power_on_state` raise a clear error before a ROM is
  loaded, instead of loading `None`.

Verification: the tests pass, and three fixed searches produce
byte-identical inputs before and after: RAM scorer, RAM with `--repair`, and
pixel from the rung-6 video. The `--repair` run triggered no repair, though,
so the repair path's edits (`score_raws`/`score_intents` accessors, the
`stop()` rebinding) are covered only by its two unit tests, which use the
in-process runner.

## Video pre-flight (run before a search)

A search takes hours per minute of video; checking the video first takes about
a minute:

```sh
tasx preflight VIDEO [--mode auto|power-on|state] [-o VIDEO.calib.json] [--json report.json]
```

It never runs the search, and it runs in two stages:
- **Container and picture**, no emulator: frame rate (from the timestamps, so
  variable frame rate shows up), dropped frames (timestamp gaps), the active
  picture box (pillar- or letterboxed) and its scale, and a black lead-in.
- **Calibration**, a minute at most:
  - **Offset.** `auto` tries `power-on` first. That's the only mode without
    the state-mode offset ambiguity, and it's accepted when the offset is
    unambiguous and the floor is within the validated range. Otherwise it
    falls back to the PoC start savestate.
  - **Offset confidence:** the paired t, ties, and cost ratio.
  - **Overlay mask.**
  - **Rendering floor,** the synced distance.
  - **Repeat structure:** the 60 fps pairing, and the repeats the stale-frame
    rule will act on.

It saves the calibration for `tasx search --video VIDEO --calib ...`, prints a
report, and ends with a verdict:

| verdict | meaning |
|---|---|
| GO | every check is inside what the degradation ladder validated |
| GO WITH CAUTION | validated, but lossy (another plugin's floor, an ambiguous offset) or not checkable (overlays in `state` mode) |
| UNTESTED | something is outside every rung (variable frame rate, floor > 1.0, scale > ×2.25, mask > 8%); the search may still work, nobody has measured it |
| NO-GO | calibration failed, or the overlay proposal was refused (exit code 1) |

Thresholds come only from measured rungs, and each check says which one
(`tasx/video/preflight.py`):
- **Rendering floor,** judged per mode, since each mode measures it on
  different frames:
  - power-on, on the boot logo: ≤ 0.03 means same setup (worst 0.014),
    ≤ 0.1 means another-plugin-like (rung 5: 0.074);
  - state mode: ≤ 0.1 means same setup (≤ 0.04).
  The logo understates gameplay differences (see rung 7).
- **Overlay mask area:** up to 8% (rung 6).
- **Scale:** up to ×2.25 (rung 4).
- **Search-time estimate:** uses 3.3–22.3 s/poll at 12 workers. 3.3 is the
  pixel scorer on easy windows (rungs 5–6, polls 0–45). 22.3 is the hardest
  stretch measured, the RAM scorer with `--repair` over the stick circle. The
  pixel scorer has never been timed on a hard stretch.

On the ladder's own videos:

| video | verdict | deciding checks |
|---|---|---|
| clean power-on (`gt60_poweron.mkv`) | GO | vi0 1, t 6.5, floor 0.000 |
| rung 6 (`r6_overlay_dropdup.mkv`) | GO | 3 drops, 8.0% mask, floor 0.000 |
| rung 5, power-on (`gt60_poweron_glide.mkv`) | GO WITH CAUTION | floor 0.074 (logo) |
| rung 5, mid-game (`gt60_glide.mkv`) | UNTESTED | offset tied with [3790, 3791] (t 0.2), floor 3.4 |
| rung 2 (`r2_30odd.mkv`), rung 4 (`r4_pillar1080_30odd_crf28.mp4`) | GO WITH CAUTION | overlays not checkable in `state` mode |
| rung 7, a real TASVideos encode (`encode_16star.mp4`) | UNTESTED | vi0 −109, t 3.6, floor 2.43 (logo) |

About repeat patterns ("a repeat on a picture VI, then a new picture"):
- **Isolated patterns are stale captures.** The pre-flight reports them as
  "stale frames", and the stale-frame rule repairs them from the next VI
  (validated: rung 6, polls 14 and 30).
- **Runs of the pattern come from SM64 itself**, and the report shows them as
  "pairing shifts". The clean power-on render has 56 such VIs, in two runs,
  checked against the emulator's own poll VIs:
  - **VIs 714–774:** after a lag frame at VI 713 the game's pictures move to
    the other VI parity, so every repeat on the usual parity matches.
  - **VIs 3714–3770**, the level-entry transition: polls stay on the usual
    parity but each picture appears one VI after its poll.
- **An earlier version of the rule broke the second case**, and that was
  caught here. It acted on every pattern, and in that stretch it would have
  given about 28 poll VIs the *next* picture. The rule now only acts on
  isolated patterns, judged over the whole video. On both clean power-on
  renders (Rice, glide64mk2) it then changes the target at none of the 2,012
  poll VIs, and rung 6's two stale frames are still repaired.

## Proof of concept

```sh
# 1. ground truth: scripted inputs from Mario idle at the castle grounds,
#    recorded as inputs + RAM trace + gameplay hashes + 80x60 frame features
.venv/bin/python -m tasx gt -o runs/basic

# 2. recover the inputs. --scorer ram = oracle (PLAN.md M2), pixel = frames (M3)
.venv/bin/python -m tasx search runs/basic --scorer ram --beam 8 --workers 8 [--polls N]
```

`search` writes `runs/basic/result_<scorer>/`: `result.m64` (power-on prefix +
recovered inputs, replayable in Mupen64Plus), `inputs.npy`, `log.jsonl` (per
poll: beam size, evaluations, cost, time) and `report.txt` with the metrics
from PLAN.md 10.3.

The PoC starts the search from a savestate with Mario already in gameplay. The
movie still starts at power-on: the menu inputs that reached that savestate are
recorded and written in front of the recovered inputs.

## What's in `tasx`

| module | |
|---|---|
| `sm64/stick.py` | exact float32 port of SM64's `adjust_analog_stick` and `atan2s` (the arctan table is read from RAM at `0x8038B000`), and the inverse table (relative yaw, magnitude) → canonical raw stick. Checked against the game: 398/398 random sticks give the same `intendedYaw` and `intendedMag`. |
| `sm64/state.py` | gameplay hash: all of RDRAM minus words the game rebuilds from the controller every frame (found empirically). Equal hash = identical future. Also the RAM observation vector. |
| `observe.py` | scorers: `ram` (Mario position/speed/facing/action, camera yaw, HP, coins) and `pixel` (80×60 normalised gray + gradient), both keyed by VI. |
| `groundtruth.py` | reaching gameplay from power-on, synthetic input scripts, recording. |
| `search.py` | the beam search (below). Runs in-process or on a `pym64` process pool. |
| `continuations.py` | "keep turning" lookahead continuations for continuously changing inputs (a stick circle): continue the world-yaw turn rate, or the raw-stick rotation, from the last two polls. Only applied to an *established* turn (same sign two polls running) or, for a turn's first poll, a large-enough world-yaw jump — never from a raw-angle reading alone (see "PoC results"). |
| `repair.py` | windowed repair (PLAN.md 5.7): desync detection (best node's recent distance above a threshold) triggers backtracking `N` polls and re-optimising a 10-30-poll window with a wider beam (level 1) and, if that still isn't enough, a separable CMA-ES + discrete button/stick mutations over the window's intended inputs (level 2). `tasx search --repair`. |
| `evaluate.py` | state-equivalence rate (bit-identical and timing-insensitive), Mario/camera equality, first divergence, position error, end-to-end `.m64` replay check (bit-identical and timing-insensitive). |

### Search (PLAN.md section 5, as implemented)

One step = one input poll. For each beam node:

1. **Stick**: neutral plus a relevance probe (two opposite full sticks). If the
   gameplay hash doesn't change, the stick doesn't matter this frame and only
   neutral is kept. Otherwise it tries the previous stick, the same world yaw
   as before, a ring of 16 world yaws, bisection down to 16 units, every
   exactly reachable yaw within ±24 of the best, and magnitudes 8/16/24. All
   choices are made in intended-yaw space using the camera yaw read *before*
   the step. Ties go to the smallest turn from Mario's facing, because running
   Mario turns at a capped rate.
2. **Buttons**: toggle A/B/Z/R and press a C button, on the two best sticks and
   on the previous stick. The two most promising new button sets get their own
   full stick search, because a button press often comes with a stick change.
3. **Scoring**: the distance at the stepped frame plus an **optimistic
   lookahead** of 3 polls. The lookahead takes the best of several
   continuations: hold the world yaw, hold the raw stick (only if the camera
   moved), let go of the stick, or (`continuations.py`) **keep turning**: carry
   on changing the world yaw, or rotating the raw stick, at the rate implied by
   the last two polls (for a stick circle / smooth camera-relative turn).
4. **Selection**: children are merged by gameplay hash. The key is the decayed
   path cost + ¼ × lookahead + a small input prior (continuity, full-magnitude
   sticks, few button changes). At most 2 nodes are kept per identical
   (Mario/camera observation, held A/B/Z/R). Only survivors get a savestate.

### Search speed

* **Execution.** A node's candidate generation (`expand_gen`) is a generator.
  It yields batches of candidates that don't depend on each other: probes, the
  ring, each bisection pair, the fine step, the magnitudes and the button
  variants. The two joint stick searches run side by side. The coordinator
  advances every beam node's generator at once and splits each batch across
  all workers, so parallelism is no longer capped by the beam width. Beam
  states live in a shared-memory arena (`StateArena`, 2 × beam slots of
  17 MB), so a task carries a slot number and raw inputs instead of a pickled
  17 MB state. Workers write survivors' states into the arena directly. The
  candidates, their order and the results are the same as the one-task-per-node
  version (checked input for input).
* **Exact lookahead pruning.** A candidate's score is the minimum over its
  continuations. Distances are ≥ 0, so a continuation stops as soon as its
  partial weighted sum proves it can't beat the current minimum, and none run
  once the minimum is 0. This saves about 4% of emulator work with identical
  scores.
* **Stick table.** `StickTable.describe` is a lookup into the precomputed
  256×256 table instead of numpy on each call.
* **Optional pruning** (`Params`, off by default; each trades accuracy for
  speed, see "PoC results"):
  `joint_margin` (joint stick search only for button sets whose best variant's
  lookahead ≤ best held + margin), `extras_margin` (extra continuations
  only when d0 ≤ the node's best d0 so far + margin), `look_margin` (no
  lookahead at all above that), `beam_tau` / `beam_min` (adaptive width: keep
  nodes within best key + τ).
* `log.jsonl` has `ops` per poll (state loads + polls), a load-independent
  measure of the work done.

## Status and findings

See the bottom of this file ("PoC results"), which is updated after each run.

## PoC results (2026-09-25, Ryzen 7 6800H, 8 workers, beam 8)

Ground truth: `runs/basic`, 271 polls (~9 s) from the castle-grounds start.
It covers running, a curve, a held jump, a short jump, a stop, a
half-magnitude walk, a C-left camera turn, a long jump, two punches, a
stick circle and a turnaround.

| scorer | polls | Mario/camera RAM exactly equal | first Mario/camera mismatch | max position error | time |
|---|---|---|---|---|---|
| ram (oracle, M2) | 271 | **81.5 %** | poll 221 (start of the stick circle) | 15.3 units | 27 min (6.0 s/poll) |
| pixel (M3, ideal frames) | 30 | 100 % | none | 0 | 4 min (8.3 s/poll) |

What these numbers mean:

* **Mario/camera equality** is the meaningful metric for now. Everything up to
  the circle (runs, both jumps, the stop, the slow walk, the camera turn, the
  long jump, the punches) is recovered exactly.
* **Gameplay-hash equality is low (7 %) on purpose.** Raw sticks such as
  `(0,70)` and `(0,127)` both mean "full forward", but after SM64 scales them
  the stick floats differ by rounding, and a few structures outside Mario keep
  that difference. The recovered movie is "the same run" as seen on screen, but
  not bit-identical RAM, so the end-to-end replay check (bit-identical final
  state) fails. PLAN.md already expects this. Either the metric needs to allow
  it, or the stick table should prefer the raw values TASers actually use.
* ~~The pixel distance never reaches exactly 0 even in sync (about 0.006).~~
  Fixed: it came from stale pixels in SM64's letterbox rows, which depend on
  process history. See "Video pipeline" below. In-sync distance is now exactly 0.

Failure modes found and fixed along the way:

1. Ties toward smaller sticks favoured wrong, "equivalent" sticks → input prior
   (continuity, full magnitude).
2. The beam filled with near-duplicates (R/C presses with no visible effect
   yet) → per-state diversity cap, keyed on Mario/camera plus held A/B/Z/R.
3. Running turn rate is capped, so yaw scores are flat over a short
   lookahead → 16-direction ring and a smallest-turn tie-break.
4. The lookahead assumed "hold the world yaw" while the player held the raw
   stick → take the best of several continuations.
5. A button press often comes with a stick change on the same frame → a full
   stick search per promising new button set.
6. A release of A only shows a frame later, and a "hold" continuation
   penalised the true input when the player stopped soon after → optimistic
   lookahead (includes "let go of the stick") and button variants on the
   previous stick.

Open problems, in order (see the 2026-09-26 entry below for progress):

1. ~~**Continuously changing inputs** (the stick circle): no continuation
   models "keep turning".~~ **Fixed**, see below: `continuations.py` +
   `repair.py`.
2. **Speed**: 6–8 s/poll ≈ 3–4 h per minute of video, against the plan's
   target of ≤ 20 min. About 1,000 evaluations per poll at ~9 ms each. The big
   wins are: skip the second full stick search when a button set doesn't beat
   the held one, stop bisecting once yaws score the same, use cheaper probes
   (hash-only, no lookahead), and let the beam shrink on clean stretches
   (adaptive width). Parallelism is limited to the beam width, because one
   node = one task.
3. **Pixel scorer over the whole clip**, then the degradation ladder
   (PLAN.md 10.2): 30 fps, H.264, scaling, a different plugin.
4. **Bit-exact equivalence of the final replayed movie** is still not
   guaranteed even when every observed poll matches Mario/camera exactly: an
   ambiguous button-hold tie (e.g. holding A one poll longer/shorter around a
   jump's edge, with no visible effect) changes an RNG call count, which
   changes cosmetic object/particle placement and audio-buffer content but not
   gameplay. See "PoC results" (2026-09-26) for the investigation.

## PoC results (2026-09-26, shared machine, 4 workers, beam 8, `--repair`)

Ground truth: `runs/basic`, same 271-poll script as above. This entry covers
three additions: (1) "keep turning" lookahead continuations for continuously
changing inputs (`continuations.py`), (2) windowed repair (`repair.py`,
PLAN.md 5.7), and (3) an investigation of bit-exact stick equivalence.

| scorer | polls | Mario/camera RAM exactly equal | first Mario/camera mismatch | max position error | state-equivalence (timing-insensitive) | repairs triggered |
|---|---|---|---|---|---|---|
| ram (oracle, M2), `runs/basic/result_ram_acc` | 271 | **100.0 %** | none | 0.00 units | 32.5 % (first divergence poll 88, benign — see below) | 0 (search alone recovered the whole clip) |

(Old 81.5%/poll-221 row above, from before this pass, is left as-is per
instructions; `wall time 2152 s` for this run is not comparable to the earlier
27 min figure — different worker count (4 vs. 8, by agent-coordination
agreement) and this run also carries the speed agent's concurrent changes to
`search.py`.)

**1. Continuously changing inputs (the stick circle, polls 221-271): fixed.**
`continuations.py` adds two more optimistic-lookahead continuations: continue
changing the *intended world yaw* at the rate seen over the last two polls
(`turn_rate`), or continue *rotating the raw stick* by the angle seen over the
last two polls (`raw_rotation`; differs from the world-yaw version when the
camera itself is turning). Both require an *established* turn — the same sign
of change on the previous poll too — except for a turn's first poll, where
`turn_rate` alone is allowed to fire from a large-enough world-yaw jump
(`Params.turn_start_d0`, gated by the candidate's own distance so it doesn't
fire on a wrong candidate). This combination, plus two smaller fixes needed to
make it work at all (below), recovers the entire stick circle and turnaround
exactly.

Two regressions were found and fixed while building this, both by running
`--polls 60` (a clean, already-solved stretch) as a canary after every change,
per the coordination note that a subset run catches regressions cheaply:

* **Bisection ranked candidates by lookahead alone.** Ranking ties by `look`
  (not `d0 + look_weight * look`, the same criterion selection uses) let the
  bisection walk toward a yaw that *anticipates* an upcoming turn instead of
  the exact one (this alone lost the stick circle's first poll, 222, before
  any turning code was added). Fixed by using the selection criterion for
  ranking too, plus a small band of yaws near Mario's *facing* angle
  (`FACE_OFFSETS`) added to the ring, since running's turn cap made the coarse
  16-yaw ring miss the exact reachable yaw near the facing angle on some
  polls.
* **`raw_rotation`'s turn-start case was too easy to trigger.** Allowing a
  turn to *start* from the raw-stick angle alone (not just from `turn_rate`'s
  world-yaw jump) let a bisection candidate a few units off "full forward" —
  which reads as several degrees of "rotation" purely from the stick's
  geometry near its pole, nothing to do with turning — pick up an extra
  optimistic continuation, and that let it *just* out-score the true, exact,
  non-turning input at a button-press poll (171, the start of the long jump's
  Z-press, on a full 0-270 run; not visible on the 215-271 subset alone,
  where poll 171 isn't included). Found by comparing `expand()`'s ranking
  with and without `turning`; fixed by making `raw_rotation` require an
  established turn always (never a turn-*start* on its own — only
  `turn_rate`'s world-yaw criterion, which is much harder to trigger by
  chance, is allowed to start one).

Net effect on the accuracy-agent's runs measured by the speed agent:
`--extras-margin 1` (gate extra lookahead continuations to candidates within
1.0 of the node's best `d0`) costs nothing on either the 0-60 or 200-271
windows and is now the default (`Params.extras_margin = 1.0`); it was
originally an opt-in speed knob but the measurements showed no accuracy loss,
so keeping it off by default was pure waste.

**2. Windowed repair (`tasx/repair.py`, PLAN.md 5.7).** Implemented but not
exercised on this ground truth (0 repairs triggered — the fixed search alone
solved all 271 polls). It runs the beam search in segments; when the best
node's mean `d0` over the last `window` polls exceeds `threshold`, the segment
stops and `[poll - back, poll + beyond)` is re-optimised: level 1 re-runs the
beam search on that window alone with `beam * beam_mult` and
`lookahead * look_mult`; level 2 (only if level 1 still exceeds the threshold)
runs a separable CMA-ES (Ros & Hansen 2008, hand-rolled — no dependency
available offline) over per-poll intended world yaw, with a chance per sample
of a discrete mutation (move a button edge, toggle A/B/Z, or toggle the stick
between neutral and full) applied to that sample's button/magnitude genome.
Fitness is total distance over the window plus `extra` polls beyond it (the
last intent held). The best of the original trajectory / level 1 / level 2 is
committed. Tested in isolation (`tests/test_accuracy.py`:
`test_window_optimisation_recovers_a_turn`, `test_repair_search_runs_end_to_end`)
with a deliberately weakened search (beam 1, no lookahead, no turning) that
does desync and repair, since the full search leaves nothing for it to do on
this ground truth. `tasx search --repair [--repair-threshold T]
[--repair-back N] [--repair-beyond N] [--no-cma]`.

**3. Bit-exact equivalence investigation.** Two questions: what RAM differs
between "equivalent" raw sticks like `(0,70)` and `(0,127)`, and does it ever
affect gameplay?

* **What differs, exactly** (`runs/acc/equiv_scan.py`: 351 swaps of a
  ground-truth stick for another raw with the same `intendedYaw`/`intendedMag`,
  30 polls followed each): only ever these regions, none of which the game
  reads to decide gameplay (`tasx/sm64/state.py` `TIMING_REGIONS`):
  - saved CPU register contexts (`__OSThreadContext`, 0x190 bytes) of the
    game's four `main.c` threads — dead temporaries and FP registers left
    over from whichever stick math last ran on that thread, restored wholesale
    from a thread's own save area on its next context switch;
  - the debug profiler's two 0x170-byte frame-timing records
    (`gProfilerFrameData`) — `osGetTime()` timestamps, display-only;
  - one 64-bit `osGetTime()` value in each of two thread stacks.
  Mechanism: a raw stick that takes a different branch in
  `adjust_analog_stick` (e.g. `(0,70)`, whose adjusted length lands exactly at
  64 and skips the `> 64` scale-down, vs. `(0,127)`, which takes it) costs a
  few dozen CPU cycles more or less, which shifts exactly where an interrupt
  lands — hence CPU state and timestamps differ, never game state. Confirmed
  with 47 further single-poll swaps sampled across the whole clip (both
  same-adjusted-float and different-adjusted-float-same-yaw cases): 0 of them
  ever changed the Mario/camera observation, in this poll or the following 30.
  `GameplayHasher(timing=False)` (also used by the search's own relevance
  probe and node-merge hash) excludes these regions: **state equivalence**, as
  opposed to bit-identical RAM.
* **A second, unrelated source of "harmless" divergence**, found while
  running the full 271-poll search rather than the scan: an *ambiguous input
  tie* (holding a button one poll longer than the ground truth, with no
  visible effect — the search is free to choose either since both give
  identical Mario/camera observations for the rest of the clip) can change how
  many times the game calls its RNG that poll. That changes `gRandomSeed16`
  and, downstream, which slots get allocated to particle/dust objects and
  their spawn parameters, and the queued audio-DSP samples — never Mario's own
  state, in this run. This is why "raw inputs identical" (72.0% on this run)
  and "state-equivalence" (32.5%) are both well below "Mario/camera equal"
  (100%): the search is finding genuinely equivalent inputs, just not
  RNG-stream-identical ones, and RNG-stream identity was never a stated goal
  (PLAN.md 10.3: "exact raw-input match is not the goal").
* **Fix applied: prefer the canonical raw a TASer/tool would use.**
  `sm64/stick.py`'s `canonical_keys` now orders same-yaw, full-magnitude raws
  by: (1) smallest `|x|+|y|` is no longer first — instead, prefer raws that
  push the stick to its **edge** (Chebyshev-max |raw|, i.e. up to 127, biggest
  first), (2) avoid `-128` (unreachable on many real controllers/tools), (3)
  prefer a raw whose *adjusted* stick actually exceeds 64 and takes the
  scale-down branch (matching how a TASer holding the stick fully over — not
  to some smaller value that happens to reach the same clamped speed — would
  play, and also making the search's own choices consistent with each other
  poll to poll, which the previous "smallest raw" rule did not: it could flip
  between `(0,64)`-exact and `(0,70)`-scaled from poll to poll for no reason).
  Partial magnitudes (8/16/24) are unaffected (unscaled either way; smallest
  `|x|+|y|` still used). This does not, and cannot, make the search
  RNG-stream-identical to a specific unknown ground-truth input choice at an
  ambiguous button tie — that is a genuine equivalence class, not a bug — but
  it does make repeated searches of the *same* clip deterministic and
  "TAS-idiomatic" in their stick choice, and it means two visually-identical
  runs now more often share a gameplay-hash too (see below).
* **Net effect on this run:** `bit-identical rate` (strict `GameplayHasher`)
  and `state-equivalence rate` (`timing=False`) are equal at 32.5% (no
  additional bit-difference from stick canonicalisation beyond the timing
  artefacts — confirms the fix works as intended for the stick choice itself).
  They don't reach 100% only because of the RNG-tie effect above, which is
  outside the stick model. The end-to-end `.m64` replay check still fails,
  both strict and timing-insensitive (`final state identical: False
  (equivalent: False)`) — expected, since state-equivalence itself diverges at
  poll 88 for the RNG reason above and never resynchronises. **Recommendation:
  for a metric with no ground truth (the video setting), Mario/camera equality
  plus `state-equivalence rate` (timing-insensitive) are the right pair to
  report; exact raw-input match and the strict end-to-end replay check are
  documented-non-goals (PLAN.md 10.3) and should not gate correctness.**

New `tasx search` flags from this pass: `--repair`
[`--repair-threshold`/`--repair-back`/`--repair-beyond`/`--no-cma`],
`--start-poll N` (start the search from the ground-truth state after N polls,
for fast iteration on a subset instead of a full run).

## Video pipeline (PLAN.md M3–M4)

Needs PyAV and OpenCV: `.venv/bin/pip install -e '.[video]'` (installs `av`,
`opencv-python-headless`) and the `ffmpeg` binary for `degrade`.

```sh
# lossless 60 fps video of the ground truth, one frame per VI (+ .json metadata)
.venv/bin/python -m tasx render-gt runs/basic                 # starts at the PoC savestate
.venv/bin/python -m tasx render-gt runs/basic --power-on      # prefix from power-on + run
# degradation ladder (PLAN.md 10.2 rungs 1-4) with ffmpeg
.venv/bin/python -m tasx degrade runs/basic/video/gt60.mkv    # -> runs/basic/video/r*.{mkv,mp4}
# calibration: crop/scale, colour, vi0 + phase  -> VIDEO.calib.json
.venv/bin/python -m tasx calibrate runs/basic/video/r3_crf23.mp4 [--mode power-on] [--check-gt runs/basic]
# search against the video instead of gt.npz (-> runs/basic/result_pixel_video_<stem>/)
.venv/bin/python -m tasx search runs/basic --video runs/basic/video/r3_crf23.mp4 --beam 8 --workers 4 --polls 60
```

| module | |
|---|---|
| `observe.py` | shared feature pipeline: 640×480 → 80×60 RGB area average → gray normalised over the SM64 viewport + gradient. The letterbox rows are masked. `warm_up_renderer` is here too. |
| `video/reader.py`, `writer.py` | PyAV decode with PTS (VFR-safe), and a lossless writer (H.264 RGB qp 0 or FFV1). |
| `video/render.py` | ground-truth rendering, one frame per VI, from a savestate or from power-on. It checks that the final state matches the ground truth. |
| `video/features.py` | `Geometry` (where the 640×480 emulator frame sits in the video, sub-pixel), `ColorModel` (per-channel gain/offset), duplicate flags, and a thumbnail cache (`.tasx_cache/`, keyed by path/size/mtime/geometry). |
| `align/timemap.py` | `vi = vi0 + round((pts − t0)·60)`; targets per VI (a missing VI `v` takes the frame at `v+1`, see below); coarse offset scan. |
| `align/calibrate.py` | active-box crop detection with sub-pixel edges, ECC refinement (used only if it lowers the feature distance), robust colour fit (kept only if it helps), and `vi0`/phase from an emulator reference. `state` mode renders 24 VIs from the savestate and re-scores the best offsets with a small greedy input fit. `power-on` mode renders 640 VIs of the intro, which takes no input. |

### Findings

* **In-sync pixel distance ≠ 0 (was ~0.006): fixed.** Rice never clears SM64's
  black letterbox (rows 0–15 and 464–479 at 640×480), so those rows keep
  stale pixels from whatever the process drew before. The stored ground truth
  was recorded in a process that had booted from power-on, which left a red
  line in row 0; search workers only loaded the savestate. Two fixes:
  1. the features ignore the letterbox;
  2. the very first frame a Rice instance renders differs by ~900 pixels
     around Mario from later renders of the same state, so every process
     renders one throw-away frame first (`warm_up_renderer`, called in
     `groundtruth.record`, `search.setup` and `render_run`).
  Measured afterwards: load-parent-then-step reproduces the recorded features
  exactly on all 271 polls, with or without a prior boot, even when an
  unrelated branch was rendered in between. `runs/basic/gt.npz` `pix` was
  regenerated; every other key is byte-identical. `frame_features` is also
  ~2× faster (integer block sums).
* **Frame timing (measured):** SM64 polls and renders in the same VI
  interval. The image changes at the VI right after the poll, which is the VI
  `advance_poll` stops at, and the next VI shows the same image. A 60 fps
  video therefore holds each game frame twice. At 30 fps either phase works:
  the search reads VI `v`, and if the video only has `v+1`, that frame shows
  the same picture. Because of this, `vi0` and `vi0±1` are often equivalent;
  the calibration's "margin" only counts offsets ≥ 2 VIs away. Images from
  VI-stepping and poll-stepping are identical at the same VI.
* The first VI after a savestate load shows a stale framebuffer, so a
  savestate-start video begins at `start_vi + 2`.

### Degradation ladder (runs/basic, beam 8, 4 workers, shared machine)

Calibration is automatic on every rung: geometry is exact on all of them
(sub-pixel on the upscaled rungs), and `vi0` lands on the true offset or one
equivalent to it (see "Frame timing" above — SM64 renders every 2 VIs, so a
60 fps `vi0±1` or a 30 fps `vi0` one game-frame off can show the identical
picture). **This ground truth has no lag** (`np.diff(gt["vi"])` is 2
everywhere), so a wrong ±1 label is indistinguishable from the right one here
and the phase column below is not a real test of PLAN.md 2.4's phase/δ
search — only the power-on rung, which starts before the intro and has no
savestate-load ambiguity, pins an unambiguous offset (`vi0 = -35`, exact).
"target d" is the mean distance between the video's targets and the ideal
ground-truth features, over all 271 polls. "confusions" is a perception-only
check (`runs/video/discrimination.py`, independent of the search): at each of
the 271 true states, the true input plus ~30 alternatives (neutral, A/B/Z, A
toggled, 16 stick directions at 4096-unit spacing, ±128..512 yaw at the true
magnitude, partial magnitudes — coarser than the search's own ±16-unit
bisection). It counts polls where an alternative that renders a *different*
image scores closer to the video's target than the true input does.

| rung | geometry | vi0 (equivalent-offset margin) | target d (mean/max) | confusions | search, polls 0-59 (Mario/camera equal, first mismatch) | search, polls 70-129 (Mario/camera equal, first mismatch) |
|---|---|---|---|---|---|---|
| ideal (ground-truth features, no video) | – | – | 0 / 0 | – | 80.0%, poll 48, pos err mean 0.397 | 33.3%, poll 90, pos err mean 1.853 |
| 1. lossless 60 fps | exact | 3790, ×1109 | 0.0000 / 0.0000 | 0/271 | 80.0%, poll 48, pos err mean 0.397 | – |
| 2. 30 fps even | exact | 3791, ×1109 | 0.0000 / 0.0000 | 0/271 | 80.0%, poll 48, pos err mean 0.397 | – |
| 2. 30 fps odd | exact | 3791, ×1109 | 0.0000 / 0.0000 | 0/271 | 80.0%, poll 48, pos err mean 0.397 | – |
| 3. H.264 CRF 23 | exact | 3789, ×243 | 0.0320 / 0.0862 | 2/271 | 80.0%, poll 48, pos err mean 0.428 | – |
| 3. H.264 CRF 28 | exact | 3790, ×29 | 0.0745 / 0.1951 | 13/271 | 80.0%, poll 48, pos err mean 0.427 | 33.3%, poll 90, pos err mean 6.934 |
| 4. upscaled 1440×1080 CRF 23 | exact (sub-pixel) | 3790, ×139 | 0.0130 / 0.0310 | 1/271 | 80.0%, poll 48, pos err mean 0.414 | – |
| 4. pillarboxed 1920×1080 CRF 23 | exact (sub-pixel) | 3790, ×71 | 0.0225 / 0.0493 | 0/271 | 80.0%, poll 48, pos err mean 0.425 | – |
| 4. pillarboxed 1080, 30 odd, CRF 28 (all at once) | exact (sub-pixel) | 3791, ×188 | 0.0335 / 0.0772 | 0/271 | 80.0%, poll 48, pos err mean 0.430 | 33.3%, poll 90, pos err mean 6.830 |
| power-on start + 37-frame black lead-in, pillarboxed 1080, 30 odd, CRF 28 | exact | -35, ×290 | 0.0331 / 0.0714 | 1/271 | 80.0%, poll 48, pos err mean 0.428 | – |

The "Mario/camera equal, first mismatch" columns are the fairest cross-rung
comparison (`Report.ram_equal`/`first_ram_mismatch`): unlike the raw
gameplay-hash rate, it isn't sensitive to "equivalent" raw sticks landing on
different bit patterns (documented above in the PoC results). **On every
rung the search from video matches the ideal-feature baseline exactly on
this metric**, run for run, under the same search code and parameters
(`--beam 8 --workers 4`; `--extras-margin 1` is already this build's
default): identical Mario/camera-equal rate and identical first-mismatch
poll on both windows checked, on all 8 rungs tested. This holds through the
combined worst case (30 fps + H.264 CRF 28 + pillarboxed 1080p) and a
power-on start with an unrecognised black lead-in. **The video/perception
side adds no measurable degradation on this clip.**

That parity is not free of caveats: the raw gameplay-hash "state-equivalence
rate" *does* differ between the ideal run and the two video rungs on the
70-129 window (13.3% vs 30.0%, identical between the two video rungs) even
though Mario/camera equality and its first mismatch (poll 90) match exactly.
The likely cause is the "ambiguous input tie" already documented above (a
button held one poll longer with no visible effect changes the hash but not
Mario/camera state) — the near-identical but not bit-identical pixel values
between the video and the ideal features are plausibly enough to break such
a tie differently, consistently, in both video runs. This needs a look
before trusting the hash-rate column across the video/ideal boundary; the
RAM-equality column is not affected.

**Recovery is markedly worse on 70-129 than on 0-59** (Mario/camera equal
33.3%/poll 90 vs 80.0%/poll 48, on *every* rung including the ideal one), but
identically so with or without video — this is the search's known
difficulty with this segment's stop / half-magnitude walk / camera turn /
long jump (see "Open problems" above), not a perception regression. Only
three rungs (ideal, `r3_crf28`, `r4_pillar1080_30odd_crf28`) were checked on
this window so far; the rest were only run on polls 0-59.

The remaining gap on 0-59 is on the search side, not perception: **the same
first-mismatch poll (48) shows up with no video at all**, i.e. scoring
directly against the recorded ground-truth features. The `ram` scorer on the
same 60 polls, same beam/workers, gets 100% (`runs/basic/result_acc_p60`), so
this was flagged to the accuracy agent as specific to the current
pixel-scorer path. The accuracy agent's subsequent fix (search.py/stick.py/
state.py) then took the `ram` scorer to 100% state-equivalence over the
*full* 271-poll clip (`--repair` present but never triggered — the search
fix alone was enough). Re-running the ideal-features pixel-scorer baseline
against the fixed code (`runs/basic/result_pixel_ideal_fixed`, same
`--beam 8 --workers 4 --polls 60`, no other flags) gives a **report
byte-identical to the pre-fix run** (80.0%, poll 48, pos err mean 0.397,
±4 evaluations from pool-scheduling noise): the fix that solved the RAM path
does not touch the pixel-scorer regression, so it remains open, and the
ladder table above (all runs pre-fix) is still current for the pixel path —
no reruns were needed.

The `discrimination.py` "confusions" column shows the small, expected effect
of lossy coding on its own: 0 at rungs 1-2 (lossless), rising to 13/271 at
CRF 28 (compression noise occasionally makes a visually-close, non-matching
alternative score marginally closer than the true frame), and back down to
0-1 at the upscaled rungs (more source bits per emulator pixel at a fixed
CRF, since the encoder now spends its bitrate on a 1440x1080 or 1920x1080
frame instead of 640x480). None of these confusions changed the beam
search's outcome in this run — the search's own bisection is finer than the
±128-512-unit steps `discrimination.py` tries — but it is the mechanism the
ladder is meant to stress as clips and inputs get harder.

### Rung 5: different graphics plugin (2026-09-26)

Source video rendered with **glide64mk2**, search rendering with **Rice** (the
default). New flags: `tasx render-gt --video-plugin`, and `--search-plugin` on
`tasx calibrate` and `tasx search`.

```sh
tasx render-gt runs/basic --power-on --video-plugin glide64mk2 -o runs/basic/video/gt60_poweron_glide.mkv
tasx calibrate runs/basic/video/gt60_poweron_glide.mkv --mode power-on --search-plugin rice --check-gt runs/basic
tasx search runs/basic --video runs/basic/video/gt60_poweron_glide.mkv --polls 45 --beam 8 --workers 12
```

**Same game, different pixels.** Replaying the Rice-recorded ground truth
under glide64mk2 gives the same VI for every poll and the same Mario/camera
RAM on all 271 polls, so this rung tests perception, not emulation. The
strict RDRAM hash differs on every poll, because each plugin writes its own
framebuffer/depth data into RDRAM. `render-gt` therefore only checks timing
when `--video-plugin` isn't Rice.

**The frames are close, but not identical.** At the correct alignment, the
pixel distance between the two plugins' frames of the same state is mean
1.59, median 1.32, max 3.94. For comparison, one poll of real motion is
mean 12.5, and the H.264 rungs above are 0.03–0.07. The plugin swap is by far
the largest perception perturbation on the ladder so far.

**About a fifth of that is a half-pixel misregistration**
(`runs/rung5_floor.py`, decoding both lossless videos at the true VIs and
using the same `Geometry` / `ColorModel` / `features` pipeline as
calibration):

| glide vs Rice, same state | mean floor |
|---|---|
| as captured (identity geometry, no colour) | 1.590 |
| + per-channel colour fit only | 1.583 |
| + best sub-pixel shift, dx = −0.5, dy = −0.5 | 1.264 |
| + shift and colour | **1.258** (median 1.03, max 3.65) |

The best shift is exactly half a pixel on both axes, which looks like the two
plugins using different pixel-centre conventions. Colour barely matters,
because the gray feature is normalised per frame. The remaining ~1.26 is real
rendering difference (filtering, shading).

**Calibration: `state` mode can't pin the offset across plugins, `power-on`
mode can.** In `state` mode (video starts at the savestate), "the video
starts one poll late" and "the player started running one poll earlier"
give almost the same frames. Only content on its own clock (idle animation,
scenery) differs: 0.065 on average over the clip (`runs/calib_confound.py`).
Against glide the true offset beats the shifted one only weakly (paired t
1.9 on polls 0–60, 2.7 over the clip), so no fitting window pins it; the
glide `state` calibration picks 3788 instead of 3790. The intro before the
title screen takes no input and changes every VI, so `power-on` mode has no
such confound. glide also goes through the intro and menus with identical
timing, so its power-on video calibrates to vi0 1 (correct), paired t 11.0,
ECC geometry (−0.1, 0.1, 638.9, 478.6), and a distance to the ground-truth
gameplay frames of 1.199, better than the hand-found half-pixel shift (1.258).

What changed in `tasx/align/calibrate.py`:
- **Ambiguity is reported, not resolved by noise.** Each offset is compared
  with its closest non-equivalent rival by a paired per-VI t statistic
  (`Calibration.align_t`) and by the cost ratio (`align_margin`). A rival is
  tied only if it fails both: t < 3 *and* ratio < ×3. With a zero floor the
  true offset reproduces the video exactly, so the ratio is decisive even
  when 8 polls give t little power (Rice `state` mode: t 2.6, ratio ×1108).
  With a floor the ratio collapses and t decides. Ties are recorded
  (`ambiguous`, `tied`), `calibrate` prints them, and `tasx search --video`
  warns. glide `state` mode is now flagged "AMBIGUOUS, tied with vi0
  [3790, 3791]" and recommends `--mode power-on`.
- **Geometry polish** (`polish_geometry`): coordinate descent on (x, y, w, h)
  over the scorer's own feature distance, after ECC. It fixes what the
  lit-area box misses. The box assumes Rice's 639 lit columns; glide lights
  640, which gives w = 641. It is also a fallback when ECC fails. It runs
  only in `power-on` mode: in `state` mode the synced reference comes from
  the approximate greedy input fit, and fitting geometry to it moved a
  correct box off-true (caught by `test_render_and_calibrate_state_start`).
- **Regression:** recalibrating all 10 earlier rung videos gives identical
  vi0 and geometry, and no ambiguity flags.

**Perception check** (`runs/rung5_discrim.py [TARGET.npy]`, correct alignment
given): at sampled polls, true input vs near misses over the search's 3-poll
window, counting only the 218 (poll, near miss) pairs that render a
different image:

| near miss | Rice target | glide, uncorrected | glide, half-pixel + colour corrected |
|---|---|---|---|
| overall | 100% | 84.9% | **95.4%** |
| A toggled | 100% | 100% | 100% |
| previous input held one poll too long | 100% | 100% | 100% |
| stick yaw +1024 / −1024 (~5.6°) | 100% | 100% / 80.5% | 100% / 95.1% |
| stick yaw +256 / −256 (~1.4°) | 100% | 87.5% / 50.0% | 97.5% / 82.5% |

The corrected run's remaining losses are all near-ties (for example 2.03 vs
2.01, 1.05 vs 1.05).

**Search, polls 0–45, pixel scorer, correct alignment given** (PLAN.md 10.4
oracle-alignment experiment; beam 8, 12 workers, no `--repair`, whose
threshold is on the RAM scale). `runs/basic_glide/` and
`runs/basic_glide_corr/` hold copies of the ground truth whose pixel targets
are the glide frames, uncorrected and corrected:

| run | Mario/camera equal | first mismatch | position error (max / mean) | raw inputs identical |
|---|---|---|---|---|
| A. Rice target, Rice search (fresh baseline) | 100% | never | 0.00 / 0.000 | – |
| B. glide target (uncorrected), Rice search | 22.2% | poll 10 | 2.46 / 1.258 | 68.9% |
| C. glide target (corrected), Rice search | 42.2% | poll 19 | **0.61 / 0.346** | 95.6% |
| D. **end to end**: glide power-on video → `calibrate --mode power-on` → `search --video` | 22.2% | poll 10 | 0.74 / 0.449 | 93.3% |

In both B and C, every action and every button matched on all 45 polls. The
misses are all the same kind: a stick a few degrees off at the start of a
run-up. `(8, 127)` instead of `(0, 127)` is ~170 yaw units (~1°). In B this
lasted 8 polls (10–17) and left Mario 1.7 units to the side. In C it lasted 2
polls (19–20) and left 0.61 units. The search then straightens the stick, but
the small sideways offset stays, because it is far below what an 80×60
feature map can see.

**Conclusion:** with a mismatched renderer and correct alignment, the pixel
scorer recovers the run almost exactly: every action and button right, 95.6%
of raw inputs identical, position within 0.61 units over 45 polls. That only
holds once the half-pixel misregistration is corrected; uncorrected, fine
stick direction is close to a coin flip. What remains is a ~1° stick
ambiguity at the start of straight run-ups, which leaves sub-unit offsets the
scorer can't see. Run D shows the same end to end from the video file, with
automatic calibration: position within 0.74 units, 93.3% of raw inputs
identical. Open questions:
1. Does the small offset stay small over longer windows, or compound into a
   visible divergence (for example at a ledge or wall)?
2. Finer perception for the remaining ~1° ambiguity: higher-resolution
   features around Mario, or a RAM-projected Mario-position prior
   (PLAN.md 3.4).
3. Videos that start mid-game with a floor (real footage from another
   emulator) have no input-free stretch to calibrate on. `state` mode
   flags them as ambiguous; resolving them needs a longer joint fit of
   offset and inputs, or accepting either offset.

### Rung 6: overlays + dropped/duplicated frames (2026-09-26)

Source: the lossless Rice power-on render (`gt60_poweron.mkv`: floor 0, and
calibration is unambiguous), so anything that goes wrong comes from the
overlays or the frame edits.

```sh
tasx overlay runs/basic/video/gt60_poweron.mkv runs/basic -o runs/basic/video/r6_overlay_dropdup.mkv \
    --dup 3818 --dup 3850 --dup 3825 --drop 3830 --drop 3866 --drop 3841
tasx calibrate runs/basic/video/r6_overlay_dropdup.mkv --mode power-on
tasx search runs/basic --video runs/basic/video/r6_overlay_dropdup.mkv --polls 45 --beam 8 --workers 12
```

`tasx overlay` (`tasx/video/overlay.py`) burns in two overlays and edits
frames:
- **Timer:** `m:ss.cc` from the VI count, so it changes on every VI.
- **Input display:** a stick circle and dot, plus A/B/Z/S and C buttons lit
  when pressed, driven by the real inputs.
- Both sit inside the viewport, bottom left, clear of SM64's HUD.
- **Duplicates** ("stale frames") at poll VIs 3818 and 3850, during the run:
  the previous composited frame is repeated, overlay included, as an encoder
  would.
- **Drops** at poll VIs 3830 and 3866.
- **Controls:** one duplicate (3825) and one drop (3841) on non-poll VIs.
- Drops leave a real gap in the timestamps (`VideoWriter.write(pts=)`); later
  frames keep their VIs, which `read_pts` confirms.

**Overlay masks** (`calibrate`, `observe.features_from_small(keep=)`,
`observe.Targets`):
- **How they're found.** After sync, and in power-on mode only (the intro is
  an exact reference), cells whose gray differs from the emulator by more
  than 24 levels in at least half the synced frames are grouped into
  bounding boxes. The cells are first dilated by 2, so an input display's
  circle and its thin letters fuse into one widget. Boxes rather than the
  differing cells, because the input display is static in the intro: a lit
  button or a moving stick dot later lands on cells that never differed.
- **How they're applied.** Gray is normalised over the kept cells only, and
  masked cells are zeroed *before* the gradient. So with the same mask on
  both sides, an overlay cancels exactly: masked features are bit-identical
  with or without it.
- **How they reach the workers.** The mask travels on the targets object
  (`Targets.keep`), so it reaches every worker and runner. The search checks
  that every worker's scorer reports the coordinator's mask cell count and
  refuses to run otherwise ("confirmed in all 12 workers").
- **What else uses it.** ECC, the geometry polish, the colour fit and
  duplicate detection all exclude the mask. `--mask x,y,w,h` adds boxes by
  hand in any mode; `--no-auto-mask` turns the proposal off.
- **Result here:** one box (feature cells rows 41–57, cols 0–20, 8% of the
  viewport) covering the input display and the timer. Synced distance 0.0000
  (0.976 before the dilation merged the widget). vi0 1, paired t 11.3: sync
  works with the overlays present.
- **No false positives:** the mask is empty on all 10 earlier rung videos and
  on the glide power-on video (H.264 noise and the plugin floor stay under
  the threshold).

**Stale frames** (`timemap.video_targets`, `fresh_parity`):
- **Drops need nothing new.** A dropped poll VI already takes the frame at
  `v + 1`, which is the second copy of the same picture.
- **Stale duplicates do need handling.** SM64 shows each game frame on a
  fresh VI and then a repeat. An *isolated* frame on a fresh VI that repeats
  its predecessor, while the next VI's frame differs, is a stale capture;
  that VI takes the frame at `v + 1`. Runs of that pattern come from SM64
  itself (see "About repeat patterns" in the pre-flight section) and are left
  alone.
- **Phase-aware.** Which VI parity is fresh is measured from the duplicate
  rates. A first version without that fired on almost every poll of
  `r3_crf23`: its calibrated vi0 is 3789, an equivalent offset that puts
  every poll on the repeat VI.
- **Scope.** Static scenes repeat on both VIs and are left alone. 30 fps
  videos have no `v + 1` frame, so the rule is off there.
- **No effect on earlier rungs:** it changes no poll-VI target on any of
  them.
- **Duplicate detection uses the mask.** Here that isn't needed: the test
  averages over the whole frame, so a few changed timer digits barely move it,
  and run C still found every repeat without a mask. A larger overlay could
  push a repeat over the threshold, though.
- **Perception check** (`runs/rung6_perception.py`: masked video targets vs
  masked features decoded from the clean video): 271 of 271 poll VIs exact.
  Before the rule, polls 14 and 30 (the stale frames) were off.

**Search, polls 0–45** (beam 8, 12 workers):

| run | Mario/camera equal | first mismatch | position error (max / mean) | raw inputs identical |
|---|---|---|---|---|
| baseline: clean video (rung 5 run A) | 100% | never | 0.00 / 0.000 | – |
| A. mask, no stale-frame rule | 86.7% | poll 39 (diverges at poll 30) | 0.92 / 0.090 | 93.3% |
| **B. mask + stale-frame rule (the rung-6 setup)** | **100%** | **never** | **0.00 / 0.000** | **100%** |
| C. no mask (stale-frame rule still on) | 100% | never | 0.00 / 0.000 | 100% |

What the runs show:
- **A vs B isolates the stale-frame rule.** Without it (A), the search
  diverged exactly at the stale frame at poll 30: it chose a half-strength
  stick, `(0, 61)`, because slowing Mario matches a frame that's one poll
  behind. That changed hidden state (the running animation) and caused small
  stick compensations from poll 39. With the rule (B), the targets at every
  poll VI are exact and the run is recovered completely.
- **B vs C isolates the mask.** On a zero-floor video it makes no difference:
  every candidate is missing the same overlay, so it adds almost the same
  distance to all of them. What the mask buys here is exact targets (synced
  distance 0).
- **Open:** whether overlays matter once there *is* a floor (overlays on
  another plugin's or real footage), where they could combine with it.
- **Open:** repeats in 30 fps and VFR videos (encoders that drop SM64's
  natural repeats), where a stale frame looks like a static scene. PLAN.md
  suggests down-weighting there; not done.

### Rung 7: a real TASVideos encode (2026-09-27)

**The data**, downloaded from TASVideos and archive.org into `runs/rung7/`
(not committed):
- **Publication** [6943M](https://tasvideos.org/6943M), "16 stars": 13:28,
  recorded on Mupen64-rr 8 with the glN64 video plugin, on the US ROM (header
  CRC matches `SUPER MARIO 64`, CRC1 0x635A2BFF).
- **Its archive.org encode:** 640×480, a constant 30.000 fps, H.264.
- **Why not the shortest publication:** that's 1 Key (4490M), but it's
  recorded on the **Japanese** ROM, as are All Trees and the JP-only speed
  routes. Only the US ROM is available here, and the RAM map is US-only.
- **Two properties of this encode:**
  - A TASVideos branding card at 0:00–0:01, black until 0:03, then the boot
    logo.
  - Two TAS-info text blocks in the top right during Bowser in the Dark World
    (~1:18–1:22 credits, ~1:24–1:27 "This is a tool-assisted recording").
    These are transient overlays. Masks only cover what's visible in the
    intro, so time-ranged masks remain open; no evaluated window overlaps them.

**1. The published movie desyncs, and one poll fixes it.**
- Replayed as published, the TAS's first input (Start at sample 117) lands a
  poll too early. Here the title screen ignores it and the attract-mode demo
  runs; the run ends with 0 stars.
- `CountPerOp` isn't the cause. 1, 2 (the default) and 3 end at 46,796,
  47,340 and 49,617 VIs against the header's 48,504, all still desynced.
- **Inserting one neutral sample before the first input makes the whole
  movie sync:** 16 stars, ending at VI 48,547 (header 48,504).
- Only k = +1 works: +2 and +3 get past the title but desync later at 10
  stars.
- The resynced movie, `runs/rung7/6943M_resynced_m64p.m64`, is the rung-7
  ground truth: the TAS's actual trajectory on this emulator.

**2. Power-on calibration needed a shorter reference.**
- The reference was 640 neutral-input VIs, assuming the intro takes no input
  until ~VI 660, as in the PoC's own movie.
- A TAS presses Start the moment the title screen allows it, ~VI 470. After
  that the encode shows a white wipe while the reference shows the Mario
  head.
- The reference is now 440 VIs (`calibrate.POWER_ON_REF_VIS`: black plus the
  logo zoom). For the encode that took calibration from ambiguous
  (vi0 −109, t 0.3, floor 22.8, ECC failed) to **vi0 −109, t 3.6, ECC cc
  0.996, logo floor 2.43**.
- **Regression:** the four earlier power-on videos keep the same vi0,
  geometry and mask, with t ≈ 6.5 (from ~11).
- **Side effect:** the logo alone separates plugins less than the Mario head
  did (glide: 0.657 → 0.074). The pre-flight's power-on floor thresholds were
  re-derived: same setup ≤ 0.03, like another plugin ≤ 0.1. They rest on
  those two measured points and are measured on the logo, which understates
  gameplay differences.
- **Pre-flight verdict for the encode: UNTESTED** (logo floor 2.43).

**3. The two emulators' timelines drift.**
- Mupen64-rr and this emulator lag differently, so after the intro the same VI
  doesn't show the same game moment. Comparing at equal VI gives distances of
  ~50.
- A per-window offset search against the resynced replay finds a
  **piecewise-constant** offset: δ = −20 VIs from the menus through the castle
  grounds, then −28 (entering the castle), −35 and −37. It steps at lag
  events, which is drift, not a desync.
- PLAN.md 2.4's automatic local offset search isn't built. The window below
  uses the measured δ (**oracle alignment**).

**4. The window:** castle-grounds gameplay, polls 1646–1800 of the resynced
movie. It runs from Mario gaining control, at the same spot as the PoC's
start, to the castle door. Long jumps, dives and rollouts; δ = −20 is stable
across 20-poll sub-windows.

**5. Real footage has a much higher floor**, encode vs this emulator's own
frames of the true trajectory:

| | gameplay distance |
|---|---|
| geometry from the logo calibration | 15.65 |
| geometry refit on gameplay frames (x +2.5, width 632.7, not 639) | **9.55** (window mean 6.8, poll 0–40: 4–6) |
| + colour fit | 9.59 |

- **Calibration misses ~40%:** the logo is centred and symmetric, so it can't
  pin horizontal scale. The window uses the gameplay-refit geometry, which
  is also oracle.
- **What's left is rendering plus encoding** (glN64 vs Rice, H.264). That's
  ~4× rung 5's gameplay floor, and ~28% of one poll of motion (24.1),
  against ~10% in rung 5.

Near-miss test on the window (`runs/rung7/discrim_window.py`, 223 pairs):

| near miss | true input wins vs this emulator's frames | vs the real encode |
|---|---|---|
| overall | 100% | **74.4%** |
| A toggled | 100% | 100% |
| held previous input one poll too long | 100% | 82.4% |
| stick yaw ±1024 (~5.6°) | 100% | 83–85% |
| stick yaw ±256 (~1.4°) | 100% | 51–66% |

**6. Search, polls 1646–1800, pixel scorer**, oracle alignment and geometry,
beam 8, 12 workers:

| run | follows the TAS through (same actions, position error ≤ 13) | Mario/camera exactly equal | position error over the window (max / mean) |
|---|---|---|---|
| A. default candidates | poll 20 (13%) | 0.6% (facing ~2° off from poll 1) | 7,576 / 2,515 |
| B. no C-button (camera) candidates, `--no-c-buttons` | poll 42 (27%) | 0.6% | 6,952 / 2,084 |

In run A, polls 1–18 follow the motion. The jump presses at polls 2–7 are
exact, but Mario's facing is off by 414 units (~2.3°) from poll 1: the yaw
resolution limit above. At poll 19 the search picks **C-Left plus a reversed
stick**: a camera move can change the whole picture enough to "explain" a
mismatch its slightly-off state can't. It then misses the TAS's dive (B) and
rollout (B+A) at polls 21–22, and the trajectory is lost. The target frames
there are fine (floor 5), so this is a search failure, not a bad target.
Without camera candidates (B), the search follows the TAS twice as far:
- It gets the dive and rollout at polls 21–22 exactly, and every action
  matches through poll 42, with position error 3–13 units.
- At poll 43 it misses the Z press that starts a long jump, presses a plain
  jump instead, and the trajectory is lost.
- So the camera press was one route to failure, not the root cause.

The root cause is the stick-direction error that starts at poll 1 and keeps
growing, which this floor can't resolve. It leaves the search in a state that
can't reproduce the next frames exactly, and later decisive inputs (dive, long
jump) are then judged from that inexact state. Nothing pulls it back: repair's
desync threshold is on the RAM scale, and there is no pixel-scale equivalent
yet.

**Rung-7 findings:**
1. Mupen64-rr movies can be made to replay here, in this case with a
   one-poll edit at the title screen.
2. Real encodes drift against this emulator's timeline, so the time map needs
   a local offset (PLAN.md 2.4).
3. The boot logo is too weak a reference for geometry and floor. Real footage
   needs calibration on gameplay.
4. At a real encode's floor, fine stick direction isn't resolvable, and
   without a pixel-scale desync detector the search doesn't recover once it
   drifts.

Open items, in order:
- a pixel-scale repair threshold (repair's 0.5 is on the RAM scale);
- local δ search;
- gameplay-based geometry calibration;
- finer perception around Mario (PLAN.md 3.4);
- time-ranged overlay masks.

### Desync repair for the pixel scorer (2026-09-27)

`--repair` used to fire when the mean best distance over the last 3 polls
exceeded 0.5. That's the RAM scale, where in-sync means exactly 0. A pixel
distance sits on a per-video floor: ~0 for the same plugin, ~1.3 for glide,
~5 on the rung-7 encode. So on a real encode the old threshold fired at every
cooldown, and on a clean one it could never tell a real desync from noise.

**The trigger** (`repair.desync_threshold`) for `--scorer pixel`:
- **Rule.** A desync is the recent 3-poll mean above
  `max(1.0, factor × baseline)`, with `--repair-factor`, default 3.
- **Baseline.** The 35th percentile of the best distances in the in-sync
  history, up to the last 300 polls.
- **The history carries across repair segments.** It leaves out the window
  being judged and the polls of any repaired window, and the trigger only arms
  after 10 polls.
- **A low quantile over a long history** means a slow derailment can't drag
  the baseline up with it. In a unit test, 200 polls at 5 followed by a
  40-poll creep to 20 leave the trigger at 15.
- **Level 2 (CMA-ES) escalation** compares the window's mean per poll with
  the trigger, not its total cost.
- **The RAM scorer is unchanged:** absolute 0.5, the same escalation rule.
  `--repair-threshold` still forces an absolute threshold for either scorer.
- **`--max-repairs`** caps the work, since a pixel repair costs minutes.

**`follows the run through poll N`** is a new line in the search report
(`Report.lost_at`): the first poll where Mario's action differs from the
ground truth or his position is off by more than 20 units. It makes "how far
the search tracked the run" objective. It reproduces the hand-read rung-7
numbers (poll 20, and 42 without camera buttons).

Validation:
- **RAM mode is unchanged.** In one process, the committed and new
  `repair.py` produce identical inputs, repair decisions and evaluation counts
  over a scenario with 4 forced repairs, all resolved by CMA-ES
  (`runs/repair_equiv.py`).
- **The 12-worker regression wasn't byte-identical,** because of something
  that predates this change. The runs differ at depth 2 of the first segment,
  before any repair code runs (1,239 vs 1,244 evaluations). Two other runs of
  the same command both give 1,239. So a multi-worker search is
  *occasionally* not reproducible. The Python scheduler reassembles results
  in submission order, so the likely source is which worker evaluates which
  batch: each worker's dynarec keeps its own code cache, and pym64's
  "invalidate only changed pages" optimisation is the prime suspect.
  Not investigated further here.
- **No false positives:** with `--repair`, the rung-5 end-to-end (glide) and
  rung-6 windows fire **0 repairs** and keep their results (22.2% follows to
  the end; 100%).
- **Rung 7 (154-poll window, beam 8, 12 workers): the repair fires, and
  CMA-ES (level 2) wins every window, but it doesn't recover the run.**

  | run | repairs | follows through | without repair | wall time |
  |---|---|---|---|---|
  | default candidates | 7 (first at poll 29, window [9, 39)) | poll 19 | poll 19–20 | 2.6 h (vs 19 min) |
  | `--no-c-buttons` | 6 (first at poll 56, window [36, 66)) | poll 41 | poll 41–42 | 2.3 h (vs 24 min) |
  | `--no-c-buttons --repair-back 40`, 80 polls | 2 (first at poll 57, window [17, 67)) | poll 41 | — | — |

  **The scorer is not the limit; the search is.** Replaying the true inputs
  against the real encode (`runs/rung7/cost_check.py`), the mean per-poll
  pixel distance over polls 9–38 is **4.95** for the truth, against 16.58
  for the repaired result. Over polls 20–59 it's **4.43**, against 41.42.
  The truth is far cheaper, yet no repair window finds it.

  **Likely cause.** Mario/camera RAM differs from poll 1 on: the ~2° facing
  drift from the first segment. Every repair window starts after that drift,
  so each one optimises a locally better continuation of a state that's
  already wrong. The triggers also fire 10–15 polls after the real loss
  (19 → 29, 41 → 56). A relative threshold of 3× a ~5 floor needs the
  distance to reach ~15 first.
  Next steps, not done here:
  - a repair window that can reach back to the segment start
  - a lower `--repair-factor`
  - seeding level 2 from the untouched-intent candidates that follow the
    run through poll 42

  Follow-up below: tightening the trigger to 1.6× made CMA-ES replace a
  correct stretch with a lower-pixel-cost wrong one (it followed through
  poll 15 instead of 31, from the true state at poll 38), so repair is
  set aside for real encodes.

### Rung 7 extraction: search options and the perception limit (2026-09-28)

**The tools.** Two new diagnostics in `runs/rung7/`:
- **Coverage probe (`coverage.py`).** Runs from the true state at each poll
  and asks: does the beam's selection rule (`search.select`) keep a child
  that stays on the true trajectory? "Stays on" means that, continued with
  the true inputs for 8 polls, it ends within 3 units in the same action.
- **Oracle probe (`feasible.py`, `recover.py`).** A RAM-oracle beam, started
  from a result's own state, shows whether a search could still get back
  onto the run from there.

New report line: **tracking rate**, the share of polls in the same action
within 20 units. Unlike `follows the run through`, a slip the run recovers
from costs only the polls it lasts.

**Search options.** All are off by default, so RAM runs and the earlier
rungs are unchanged. Each one fixes a failure the coverage probe found:

| option | failure it fixes |
|---|---|
| `--pair-toggles` | Z → Z\|B\|A (dive from a long jump) needs two buttons on one poll |
| `--greedy-slots N` | the crouch at poll 43 has the best frame (4.34 vs 4.90), but the lookahead holds Z without the A that makes it a long jump, so it ranked 90th |
| `--button-slots N` | the A press at poll 69 is invisible until the B at 70; the right child ranked 46th |
| `--prior-weight`, `--repeat-prior` | a prior on the pixel scale; the TAS holds one raw stick through a dive slide (polls 56–68) while the encode's noise favours other sticks |
| `--twin-cap N` | Z\|B\|R, Z\|R, B\|R and Z\|B give the same frame and scores, and took 4 beam nodes |
| `--press-mags …`, `--mag-refine` | B\|A at stick magnitude ~18 is a different action from full magnitude (poll 103) |
| `--clip X` | the encode frame at poll 88 is broken (87 even for the true inputs) and swamped the lookaheads |
| `--pos-grid`, `--bucket-cap` | beam diversity by Mario's position cell |
| `--pilot RUN/inputs.npy` | a second pass rescoring the top children by rollouts of a previous pass |

With them, from the true state at poll 38, the search follows the run for
31 polls, where it managed 4 before. Of the 9 polls in 1–145 where the true
path used to fall out of the beam (55, 69, 70, 74, 80, 83, 86, 89, 103),
it now misses 4: polls 70 and 74 (the direction of a partial stick, 7–11
units off) and poll 89 (a stick difference the encode can't see).

**Whole window from poll 0 (`full_v2`):** the result follows the run
through poll 44 (42 before), with a tracking rate of **32.5%** over 154
polls (27.9% before). Command:

    tasx --start-cache runs/rung7/win/start.state search runs/rung7/win --scorer pixel \
      --polls 154 --beam 8 --workers 12 --no-c-buttons --pair-toggles --greedy-slots 4 \
      --button-slots 4 --prior-weight 0.4 --repeat-prior 0.5 --mag-refine --twin-cap 1 \
      --clip 25 --press-mags 12 18 24

About 16 s per poll, against 7 s without the options.

**Why it still loses the run at poll 45.** During polls 28–36 Mario drifts
8–12 units off the true path while in the air, and the encode can't show
it:
- **The signal is tiny.** An 8–9-unit error changes the emulator's own
  frame by about 0.2 in pixel distance, while emulator-versus-encode
  differences are about 4.2 (`visibility.py`).
- **At polls 32–37 there's no signal at all:** both positions score the
  same against the encode.
- **Finer features don't help.** At 160×120 and 320×240 the encode still
  separates the two positions by only ~0.1 per poll (`resolution_check.py`).

The drift makes Mario land one poll late at poll 45, and the run is lost
from there. The RAM oracle shows where it's decided:
- **Started at poll 28 or earlier,** it lands on time (1.6–3.6 units off).
- **Started at poll 36,** it lands late too.
- **After a late landing,** it recovers only briefly: 6 units off by
  poll 50, then 75 units off in the slide from poll 54.

So the run has to be tracked to within a few units through a stretch the
encode can't see.

**What didn't work:**
- **Pilot rollouts,** even with the true inputs as the pilot: changing one
  poll and then replaying a fixed pilot can't fix a drift that needs
  corrections over many polls.
- **Position-diverse buckets:** the drift reached 12 units by poll 35.
- **The segment polish (`tasx/polish.py`):** rotate or rescale a run of
  identical inputs, or move its start, when the total distance to the
  window's end drops. It gains little and compensates instead of
  converging.

The objective itself is sound:
- **Polishing from the true inputs stays on them,** within 1.6 units over
  70 polls (at most 0.7 on nearly every poll).
- **Over polls 0–49 the true inputs score 249.3,** against 261–263 for
  every path found.

The next step is an optimiser that adjusts many polls jointly against that
long-horizon total.

**Joint optimisers (tried after this, none helped).** All start from
`full_v2`. The scripts are in `runs/rung7/`, and `tasx/polish.py` gained a
per-poll mode.

| attempt | result |
|---|---|
| **per-poll coordinate descent** over polls 8–45, judged up to poll 50 | local optimum: 262.2 → 261.9 over polls 0–49 (true inputs: 249.3) |
| **CMA-ES over a smooth yaw-offset curve** (knots every 2 polls, 23 dims) over polls 0–43, judged up to poll 46 | 238.7 → 230.1, *below* the true inputs' 230.8, but still lands late at poll 45: the late landing costs only ~1.4, so noise fitting over 45 polls wins |
| **the same, judged up to poll 56,** with the later inputs allowed to shift a poll earlier or later | stalls at 294.9 (true inputs: 275.8): an on-time landing needs landing, dive timing and dive direction to change together |
| **projection test:** the truth's per-poll yaw with v2's buttons and magnitudes | lands late: the yaw curve alone is the wrong parameter family |
| **wide position-diverse beam** (24 + 8 nodes, 2-unit cells) from `pass3`'s state at poll 28, where it was 2 units off | drifted to 24 units off, then lost the run at poll 43: with little real signal, more variety gave the encode's noise more wrong paths to pick from |

The limit is what the video can resolve. A position error of a few units
during polls 28–37 decides a landing at poll 45 that the encode can barely
separate. What's left to try is getting more signal out of the video: a
renderer closer to glN64, which recorded the encode (the ~4.2 gap to the
encode is the noise floor), or a crop around Mario and the camera's focus.

### Testing note

`.venv/bin/python -m pytest tests pym64/tests -q` fails at collection with
"import file mismatch" — both directories have a `test_sm64.py` and pytest's
default (`rootdir`-relative) import mode needs unique basenames across the
whole run. This predates the video work; the two directories still pass run
separately: `pytest tests -q` and `pytest pym64/tests -q` (28 + 28, used
throughout this pass). `--import-mode=importlib` does not fix it either — it
trips a separate, unrelated `ModuleNotFoundError: pym64.paths` from
`pym64/tests/conftest.py`'s ROM-skip check. Renaming one of the two
`test_sm64.py` files would fix the collection but touches a file shared with
another agent, so it's left for whoever owns naming there.

### What's left (video/perception side)

* The pixel-scorer-specific poll-48 regression above (search side, flagged,
  not fixed here).
* The hash-rate discrepancy on the 70-129 window between ideal and video
  scoring, noted above — needs isolating before the raw state-equivalence
  column is trusted across that boundary.
* PLAN.md 2.4's local `δ` search and lag/drift handling: nothing in this
  ground truth has lag, so it's untested; `align/timemap.py` has the mapping
  but no per-node `δ` yet.
* Duplicate-frame down-weighting (`video/features.duplicates`) is computed
  but not yet fed into the scorer/targets.
* The 160×120 SSIM re-ranking tier of PLAN.md 3.3 (only the 80×60 gray+grad
  metric is wired up).
* Overlay masks (PLAN.md 3.1 point 4).
* Ladder rungs 5+ (different video plugin, overlays + dropped frames, real
  TASVideos encodes, console capture) — out of scope for M3-M4.
* Only 3 of the 8 video rungs were checked on the harder 70-129 window; the
  rest were only run on 0-59.
