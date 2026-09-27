"""Video / alignment pipeline: tasx.observe features, tasx.video, tasx.align."""
import numpy as np
import pytest

from tasx.observe import (EMU_H, EMU_W, VIEW_BOTTOM, VIEW_TOP, downscale, features_from_small,
                          frame_features, pixel_distance)

av = pytest.importorskip("av")
cv2 = pytest.importorskip("cv2")

from tasx.align.calibrate import (detect_bbox, fit_color, geometry_from_bbox,  # noqa: E402
                                  refine_geometry_ecc)
from tasx.align.timemap import TimeMap, frame_vis_rel, offset_costs, video_targets  # noqa: E402
from tasx.video.features import ColorModel, Geometry, duplicates, features  # noqa: E402
from tasx.video.reader import iter_frames, probe  # noqa: E402
from tasx.video.writer import VideoWriter  # noqa: E402


def _scene(seed=0, h=EMU_H, w=EMU_W):
    """A textured 640x480 frame with SM64's black letterbox."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 256, (24, 32, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    img = base.copy()
    img[:16] = 0
    img[464:] = 0
    img[:, 639] = 0
    return img


def test_downscale_is_block_mean():
    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ref = img.astype(np.float32).reshape(60, 8, 80, 8, 3).mean(axis=(1, 3))
    assert np.abs(downscale(img) - ref).max() < 1e-4


def test_letterbox_rows_are_ignored():
    a = _scene()
    b = a.copy()
    b[0, 200:400] = (255, 0, 0)          # stale pixels Rice leaves in the letterbox
    b[470:, :] = 90
    assert pixel_distance(frame_features(a), frame_features(b)) == 0.0
    f = frame_features(a)
    assert not f[:, :VIEW_TOP].any() and not f[:, VIEW_BOTTOM:].any()


def test_geometry_identity_matches_emulator_features():
    img = _scene(1)
    small = Geometry.identity().to_emu(img)
    assert np.abs(small - downscale(img)).max() < 1e-3
    assert pixel_distance(features_from_small(small), frame_features(img)) < 1e-9


def test_geometry_padding_outside_video():
    img = _scene(2)
    g = Geometry(-8, -8, EMU_W, EMU_H)       # emulator frame hangs over the top-left edge
    s = g.to_emu(img)
    assert s.shape == (60, 80, 3) and s[0, 0].max() < 64


def test_bbox_and_geometry_upscaled_pillarbox():
    frames = []
    for seed in range(4):
        e = _scene(seed)
        up = cv2.resize(e, (1440, 1080), interpolation=cv2.INTER_LANCZOS4)
        v = np.zeros((1080, 1920, 3), np.uint8)
        v[:, 240:1680] = up
        frames.append(v)
    bbox = detect_bbox(frames)
    assert abs(bbox[0] - 240) <= 2 and abs(bbox[1] - 36) <= 2 and abs(bbox[3] - 1044) <= 2
    g = geometry_from_bbox(bbox)
    assert abs(g.x - 240) < 3 and abs(g.y) < 3 and abs(g.w - 1440) < 6 and abs(g.h - 1080) < 6
    d = pixel_distance(features_from_small(g.to_emu(frames[0])), frame_features(_scene(0)))
    assert d < 0.01


def test_ecc_recovers_offset():
    e = _scene(5)
    true = Geometry(12.0, 7.0, 960.0, 720.0)
    M = np.array([[true.w / EMU_W, 0, true.x], [0, true.h / EMU_H, true.y]], np.float32)
    v = cv2.warpAffine(e, M, (1000, 760), flags=cv2.INTER_LINEAR)
    g, cc = refine_geometry_ecc(v, e, Geometry(9.0, 10.0, 955.0, 725.0))
    assert cc > 0.95
    assert abs(g.x - true.x) < 1 and abs(g.y - true.y) < 1 and abs(g.w - true.w) < 2


def test_color_fit_recovers_gain_offset():
    rng = np.random.default_rng(3)
    emu = rng.uniform(0, 255, (5, 60, 80, 3)).astype(np.float32)
    gain, off = np.array([0.9, 1.1, 0.8]), np.array([5.0, -3.0, 10.0])
    vid = (emu - off) / gain                  # emu = gain * vid + off
    m = fit_color(vid, emu)
    assert np.allclose(m.gain, gain, atol=1e-3) and np.allclose(m.offset, off, atol=0.05)
    assert np.abs(m.apply(vid) - emu).max() < 0.1


def test_duplicates():
    s = np.random.default_rng(0).uniform(0, 255, (4, 60, 80, 3)).astype(np.float32)
    s = s[[0, 0, 1, 2]] + 0.1
    assert duplicates(s).tolist() == [False, True, False, False]


def test_video_targets_30fps_fallback():
    pts = np.arange(10) / 30.0
    feats = np.arange(10, dtype=np.float32)[:, None, None, None] * np.ones((1, 2, 60, 80), np.float32)
    # frames on odd VIs: the poll VI (even) takes the frame of the next VI
    tg = video_targets(TimeMap(101, 0.0), pts, feats)
    assert tg[100][0, 0, 0] == 0 and tg[101][0, 0, 0] == 0 and tg[102][0, 0, 0] == 1
    tg = video_targets(TimeMap(100, 0.0), pts, feats, vi_min=100, vi_max=110)
    assert tg[100][0, 0, 0] == 0 and tg[104][0, 0, 0] == 2 and 99 not in tg


def test_offset_costs_finds_planted_offset():
    rng = np.random.default_rng(0)
    ref = {v: features_from_small(rng.uniform(0, 255, (60, 80, 3))) for v in range(500, 540)}
    vfeats, pts = [], []
    for k in range(80):                    # 30 fps video whose frame 0 shows VI 489
        v = 489 + 2 * k
        vfeats.append(ref[v] if v in ref else features_from_small(rng.uniform(0, 255, (60, 80, 3))))
        pts.append(k / 30.0 + 0.5)
    costs = offset_costs(frame_vis_rel(np.array(pts)), np.stack(vfeats), ref)
    assert costs[0][1] == 489 and costs[0][0] < 1e-9


def test_writer_reader_lossless_round_trip(tmp_path):
    frames = [_scene(s) for s in range(5)]
    p = tmp_path / "t.mkv"
    with VideoWriter(p, fps=60) as w:
        for f in frames:
            w.write(f)
    got = list(iter_frames(p))
    assert len(got) == 5
    assert all(np.array_equal(f, g[2]) for f, g in zip(frames, got))
    rel = frame_vis_rel(np.array([g[1] for g in got]))
    assert rel.tolist() == [0, 1, 2, 3, 4]
    assert probe(p).width == 640
    assert [i for i, _, _ in iter_frames(p, only={1, 3})] == [1, 3]


def test_features_with_color_model():
    s = np.random.default_rng(1).uniform(0, 200, (2, 60, 80, 3)).astype(np.float32)
    f0 = features(s)
    f1 = features(s * 0.5 - 3.0, ColorModel([2.0, 2.0, 2.0], [6.0, 6.0, 6.0]))
    assert np.abs(f0 - f1).max() < 1e-4


# ---------------------------------------------------------------------------
# emulator (skipped without a ROM)


def test_render_and_calibrate_state_start(emu, ingame, tmp_path):
    from pym64 import Input
    from tasx.align.calibrate import calibrate, targets_from_video
    from tasx.groundtruth import record
    from tasx.video.render import render_run

    inputs = [Input(y=127)] * 12 + [Input("A", y=127)] * 4 + [Input(x=90, y=40)] * 8
    gt = record(emu, ingame, inputs)
    vals = np.array([i.value for i in inputs], np.uint32)
    meta = render_run(emu, vals, tmp_path / "gt.mkv", start=ingame)
    assert meta["first_vi"] == ingame.vi_count + 2 and meta["final_hash"] == int(gt["hash"][-1])
    assert meta["poll_vis"] == gt["vi"].tolist()
    cal = calibrate(tmp_path / "gt.mkv", emu, ingame, "state", cache_dir=tmp_path / "c", log=lambda s: None)
    tg = targets_from_video(tmp_path / "gt.mkv", cal, cache_dir=tmp_path / "c")
    # in sync, video targets equal the directly recorded features exactly
    ds = [pixel_distance(tg[int(v)], gt["pix"][i]) for i, v in enumerate(gt["vi"])]
    assert max(ds) == 0.0


def test_in_sync_distance_is_zero_after_loads(emu, ingame):
    """Search-style evaluation (load the parent state, step one poll) reproduces
    the recorded features exactly, whatever the process rendered before."""
    from pym64 import Input
    from pym64.sm64 import SM64
    from tasx.groundtruth import record
    from tasx.observe import Scorer

    inputs = [Input(y=127)] * 6 + [Input("B")] + [Input(x=-100, y=20)] * 5
    gt = record(emu, ingame, inputs)
    sc = Scorer("pixel", {int(v): gt["pix"][i] for i, v in enumerate(gt["vi"])})
    g = SM64(emu)
    emu.load_state(ingame)
    states = [ingame]
    for inp in inputs:
        emu.set_input(inp)
        emu.advance_poll()
        states.append(emu.save_state())
    for i in reversed(range(len(inputs))):     # unrelated frame rendered in between
        emu.load_state(states[i])
        emu.set_input(inputs[i])
        emu.advance_poll()
        assert sc.distance(emu, g) == 0.0


def test_paired_t():
    from tasx.align.timemap import paired_t

    best = {k: 1.0 for k in range(20)}
    assert paired_t(best, {k: 1.5 for k in range(20)}) == float("inf")      # worse everywhere, same amount
    assert paired_t(best, dict(best)) == 0.0                                 # identical
    rng = np.random.default_rng(0)
    noisy = {k: 1.0 + rng.normal(0, 1.0) for k in range(20)}                 # not consistently worse
    assert abs(paired_t(best, noisy)) < 3.0
    clear = {k: 1.5 + rng.normal(0, 0.1) for k in range(20)}                 # consistently worse
    assert paired_t(best, clear) > 10.0
    assert np.isnan(paired_t({0: 1.0}, {0: 2.0}))                            # too few common keys


def test_polish_geometry_recovers_a_half_pixel_shift():
    """A textured frame rendered half a pixel off: polish_geometry, started at the
    identity box, moves to the shift that makes the resampled video match."""
    import cv2
    from tasx.align.calibrate import polish_geometry
    from tasx.observe import frame_features
    from tasx.video.features import Geometry

    rng = np.random.default_rng(1)
    base = cv2.resize(rng.integers(0, 256, (60, 80, 3)).astype(np.float32), (640, 480),
                      interpolation=cv2.INTER_CUBIC)
    base = np.clip(base, 0, 255).astype(np.uint8)
    # the "video" shows the emulator picture moved by (-0.5, -0.5) video pixels
    M = np.array([[1, 0, -0.5], [0, 1, -0.5]], np.float32)
    video = cv2.warpAffine(base, M, (640, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g, c0, c1 = polish_geometry([video], [frame_features(base)], Geometry.identity())
    assert c1 < 0.5 * c0
    assert abs(g.x + 0.5) <= 0.2 and abs(g.y + 0.5) <= 0.2
    assert abs(g.w - 640) <= 1.0 and abs(g.h - 480) <= 1.0


def _paired_video(n_game_frames=20, stale_at=None, shift=0):
    """Synthetic 60 fps SM64-like clip: game frame g is shown on VIs 2g and 2g+1
    (features = g). ``stale_at`` = a fresh VI whose frame repeats the previous
    one. ``shift`` = calibration off by that many VIs (vi0 - 1 is equivalent)."""
    from tasx.align.timemap import TimeMap
    frames, dup = [], []
    for vi in range(2 * n_game_frames):
        g = vi // 2
        if stale_at is not None and vi == stale_at:
            g = (vi - 1) // 2                               # repeats the previous VI's picture
        frames.append(g)
    for k, g in enumerate(frames):
        dup.append(k > 0 and g == frames[k - 1])
    pts = np.arange(len(frames)) / 60.0
    feats = np.array(frames, float)[:, None]
    return TimeMap(0 - shift, 0.0), pts, feats, np.array(dup)


def test_stale_frame_rule_repairs_a_repeat_on_a_fresh_vi():
    from tasx.align.timemap import video_targets
    tm, pts, feats, dup = _paired_video(stale_at=20)            # VI 20 should show game frame 10
    assert video_targets(tm, pts, feats, dup=None)[20][0] == 9  # without the rule: the stale picture
    tg = video_targets(tm, pts, feats, dup=dup)
    assert tg[20][0] == 10                                      # repaired from VI 21
    assert all(tg[v][0] == v // 2 for v in range(0, 38, 2))     # every fresh VI right


def test_stale_frame_rule_is_phase_aware():
    """Calibrated one VI early (equivalent offset): polls land on the repeat VIs,
    which are all duplicates, and the rule must not move them to the next frame."""
    from tasx.align.timemap import fresh_parity, video_targets
    tm, pts, feats, dup = _paired_video(shift=1)
    assert fresh_parity(tm.vis(pts), dup) == 1
    tg, plain = video_targets(tm, pts, feats, dup=dup), video_targets(tm, pts, feats, dup=None)
    assert all(np.array_equal(tg[v], plain[v]) for v in plain if v % 2 == 0)


def test_masked_features_ignore_an_overlay():
    from tasx.observe import features_from_small
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 255, (60, 80, 3)).astype(np.float32)
    b = a.copy()
    b[44:52, 2:14] = 255.0                                      # a burned-in overlay
    keep = np.ones((60, 80), bool)
    keep[42:54, 0:16] = False
    assert np.array_equal(features_from_small(a, keep), features_from_small(b, keep))
    assert not np.array_equal(features_from_small(a), features_from_small(b))


def test_propose_mask_finds_an_overlay_and_nothing_else():
    from tasx.align.calibrate import propose_mask
    rng = np.random.default_rng(1)
    emu = [rng.uniform(0, 255, (60, 80, 3)).astype(np.float32) for _ in range(20)]
    noisy = [e + rng.normal(0, 3, e.shape).astype(np.float32) for e in emu]   # compression-like noise
    assert propose_mask(noisy, emu)[0] == []
    over = [n.copy() for n in noisy]
    for o in over:
        o[45:50, 3:12] = 255.0
    boxes, area = propose_mask(over, emu)
    assert len(boxes) == 1 and 0 < area < 0.1
    r0, c0, r1, c1 = boxes[0]
    assert r0 <= 45 and r1 >= 50 and c0 <= 3 and c1 >= 12


def test_preflight_frame_timing():
    from tasx.video.preflight import frame_timing
    t60 = frame_timing(np.arange(600) / 60.0)
    assert t60["kind"] == "60" and t60["drops"] == 0 and t60["irregular"] == 0
    t30 = frame_timing(np.arange(300) / 30.0)
    assert t30["kind"] == "30" and t30["drops"] == 0
    pts = np.delete(np.arange(600) / 60.0, [100, 250, 400])       # three dropped frames
    d = frame_timing(pts)
    assert d["kind"] == "60" and d["drops"] == 3 and d["irregular"] == 0
    rng = np.random.default_rng(0)
    vfr = np.cumsum(rng.choice([1, 2, 1.5], 600)) / 60.0           # 1.5-VI intervals: irregular
    assert frame_timing(vfr)["irregular"] > 0.05


def test_preflight_leadin_and_verdict():
    from tasx.video.preflight import Report, black_leadin, verdict
    small = np.zeros((10, 60, 80, 3), np.float32)
    small[4:] = 120.0
    assert black_leadin(small) == 4
    r = Report("v")
    r.add("a", "x", "ok")
    assert verdict(r) == "GO"
    r.add("b", "x", "caution")
    assert verdict(r) == "GO WITH CAUTION"
    r.add("c", "x", "untested")
    assert verdict(r).startswith("UNTESTED")
    r.add("d", "x", "fail")
    assert verdict(r) == "NO-GO"


def test_stale_frame_rule_leaves_runs_alone():
    """SM64 itself can put new pictures one VI late for a stretch (seen in the
    level-entry transition): every fresh VI then 'repeats', a run of the pattern.
    Only an isolated repeat is a stale capture; a run must be left alone."""
    from tasx.align.timemap import TimeMap, video_targets
    frames = []
    for vi in range(80):
        g = vi // 2
        if 30 <= vi < 50:
            g = (vi - 1) // 2                  # pictures shifted one VI late in this stretch
        frames.append(g)
    dup = np.array([k > 0 and g == frames[k - 1] for k, g in enumerate(frames)])
    tm, pts, feats = TimeMap(0, 0.0), np.arange(len(frames)) / 60.0, np.array(frames, float)[:, None]
    tg, plain = video_targets(tm, pts, feats, dup=dup), video_targets(tm, pts, feats, dup=None)
    assert all(np.array_equal(tg[v], plain[v]) for v in plain)
