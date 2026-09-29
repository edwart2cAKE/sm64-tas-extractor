import math

import numpy as np

from pym64 import Input
from tasx.continuations import (Hist, raw_rotation, rotate_raw, turn_rate, turning_policies)
from tasx.sm64.state import GameplayHasher
from tasx.sm64.stick import FULL_MAG, canonical_keys, stick_table


def test_turn_rate_and_raw_rotation():
    assert turn_rate(0x1000, Hist(0, 0x0800, 0, 0x0400)) == 0x800
    assert turn_rate(0x0800, Hist(0, 0x1000, 0, 0x1400)) == -0x800
    assert turn_rate(0xFF00, Hist(0, 0x0100, 0, 0x0300)) == -0x200    # wraps around
    assert turn_rate(0x1000, Hist(0, 0x1000, 0, 0x0800)) is None       # holding, not turning
    assert turn_rate(0x9000, Hist(0, 0x1000, 0, 0x0800)) is None       # a new direction
    assert turn_rate(0x1000, Hist(0, None)) is None
    # only an established turn is continued (straight run before a curve: no)
    assert turn_rate(0x1000, Hist(0, 0x0F00, 0, 0x0F00)) is None
    assert turn_rate(0x1000, Hist(0, 0x0F00, 0, 0x1200)) is None       # turned the other way
    circle = Hist(Input(x=0, y=100).value, None, Input(x=-20, y=97).value, None)
    a = raw_rotation(Input(x=20, y=97), circle)
    assert a is not None and math.isclose(a, -math.radians(11.65), abs_tol=0.01)
    assert raw_rotation(Input(x=20, y=97), Hist(Input(x=0, y=100).value)) is None   # no history
    assert raw_rotation(Input(x=20, y=97), Hist(0)) is None       # previous stick neutral
    # first step of a turn: only a deliberate one, and only when the caller allows it.
    # This is world-yaw only (turn_rate): raw_rotation never starts a turn on its own
    # (poll 171 of runs/basic: a several-degree raw-angle "rotation" reads off a
    # bisection candidate a few units from full forward, next to a straight hold,
    # purely from the stick's geometry near its pole -- not a deliberate turn).
    assert turn_rate(0x1000, Hist(0, 0x0800, 0, 0x0800), allow_start=True) == 0x800
    assert turn_rate(0x1000, Hist(0, 0x0F50, 0, 0x0F50), allow_start=True) is None   # tiny
    start = Hist(Input(x=0, y=100).value)
    assert raw_rotation(Input(x=20, y=97), start, allow_start=True) is None
    assert raw_rotation(Input(x=8, y=127), Hist(Input(x=0, y=127).value), allow_start=True) is None


def test_rotate_raw_keeps_length_and_clips():
    assert rotate_raw(0, 100, -math.pi / 2) == (100, 0)
    assert rotate_raw(0, 100, math.pi) == (0, -100)
    assert rotate_raw(127, 127, math.pi / 4) == (0, 127)          # |180| clipped to int8


class _FakeTable:
    def raw_for_world(self, world, cam, mag):
        return (world & 0xFFFF) >> 9, cam & 0x7F


def test_turning_policies_continue_the_turn():
    inp = Input(x=20, y=97)
    pols = turning_policies(_FakeTable(), inp, 0x1800, FULL_MAG,
                            Hist(Input(x=0, y=100).value, 0x1000, Input(x=-20, y=97).value, 0x0800))
    assert len(pols) == 2
    world_pol, raw_pol = pols
    assert world_pol(0, 0) == Input(x=0x2000 >> 9, y=0)          # world + 1 x rate
    assert world_pol(2, 0) == Input(x=0x3000 >> 9, y=0)          # world + 3 x rate
    x1, y1 = raw_pol(0, 0).x, raw_pol(0, 0).y
    assert x1 > 20 and y1 < 97                                    # keeps rotating clockwise
    assert turning_policies(_FakeTable(), inp, 0x1000, FULL_MAG, Hist(inp.value, 0x1000)) == []


def test_canonical_full_stick_is_the_edge():
    xs = np.array([0, 0, 0, 1])
    ys = np.array([70, 100, 127, 127])
    order = np.lexsort(canonical_keys(xs, ys, FULL_MAG))
    assert (xs[order[0]], ys[order[0]]) == (0, 127)


def test_stick_table_prefers_edge_raws(emu, ingame):
    emu.load_state(ingame)
    T = stick_table(emu.rdram)
    assert T.raw_for(0x8000) == (0, 127)
    assert T.raw_for(0x4000) == (127, 0)
    _, xs, ys = T.levels[FULL_MAG]
    ax = np.where(np.abs(xs) >= 8, np.abs(xs) - 6, 0)
    ay = np.where(np.abs(ys) >= 8, np.abs(ys) - 6, 0)
    assert np.mean(ax * ax + ay * ay > 64 * 64) > 0.99             # scaled branch, like TAS inputs


def test_timing_insensitive_hash(emu, ingame):
    """(0,127) and (0,70) are both full forward, but only (0,127) runs the scaling
    branch of adjust_analog_stick; the CPU-timing artefacts differ, the gameplay not."""
    strict, equiv = GameplayHasher(emu.rdram), GameplayHasher(emu.rdram, timing=False)
    out = []
    for y in (127, 70):
        emu.load_state(ingame)
        for _ in range(12):
            emu.step(Input(x=0, y=y))
        out.append((strict(), equiv()))
    assert out[0][1] == out[1][1]
    assert out[0][0] != out[1][0]


def test_sep_cma_minimises_a_shifted_sphere():
    from tasx.repair import SepCMA

    rng = np.random.default_rng(0)
    target = np.array([3.0, -2.0, 5.0, 0.5, -4.0, 1.0])
    es = SepCMA(np.zeros(6), 2.0, 12, rng)
    for _ in range(120):
        xs = es.ask()
        es.tell(xs, [float(np.sum((x - target) ** 2)) for x in xs])
    assert np.allclose(es.mean, target, atol=1e-2)


def test_mutate_discrete_changes_one_poll():
    from tasx.repair import mutate_discrete

    rng = np.random.default_rng(1)
    mags, buttons = [32.0] * 6, [0, 0, int(1 << 15), int(1 << 15), 0, 0]
    for _ in range(50):
        m2, b2 = mutate_discrete(mags, buttons, rng)
        diff = sum(a != b for a, b in zip(m2, mags)) + sum(a != b for a, b in zip(b2, buttons))
        assert diff <= 1
    assert mags == [32.0] * 6                                     # inputs not modified in place


def test_window_optimisation_recovers_a_turn(emu, ingame):
    """Level-2 repair: a 6-poll window with a steadily turning stick, seeded with
    the stick held straight, is pulled toward the target trajectory."""
    from tasx import repair as R
    from tasx import search as S
    from tasx.sm64.state import ram_obs
    from pym64.sm64 import SM64

    g = SM64(emu)
    emu.load_state(ingame)
    for _ in range(10):
        emu.step(Input(x=0, y=127))
    start = emu.save_state()
    truth = [Input(x=int(100 * math.sin(a)), y=int(100 * math.cos(a)))
             for a in np.linspace(0, 1.2, 10)]
    targets = {}
    for inp in truth:
        emu.step(inp)
        targets[emu.vi_count] = ram_obs(g)
    runner = S.LocalRunner(emu, "ram", targets, S.Params(), start)
    handle = runner.arena.put(0, start)
    seed_ds, seed_intents = R.score_raws(emu, handle, [Input(x=0, y=127).value] * 6)
    rp = R.RepairParams(popsize=10, generations=25, sigma0=8.0)
    fit, raws, evals = R.optimise_window(runner, handle, seed_intents, 4, rp, np.random.default_rng(0))
    seed_fit = R.total(R.score_intents(emu, handle, seed_intents, 4)[0])
    assert len(raws) == 6 and evals > 1
    assert fit < 0.5 * seed_fit


def test_repair_search_runs_end_to_end(emu, ingame):
    """Desync detection + level 1/2 repair on a short stick circle with a deliberately
    weak search (beam 1, no lookahead, no turning); the repaired result must not be
    worse than the plain search and every repair is logged."""
    from tasx import repair as R
    from tasx import search as S
    from tasx.sm64.state import GameplayHasher, ram_obs
    from pym64.sm64 import SM64

    g = SM64(emu)
    emu.load_state(ingame)
    start = emu.save_state()
    truth = [Input()] * 2 + [Input(x=int(100 * math.sin(a)), y=int(100 * math.cos(a)))
                             for a in np.linspace(0, 2.4, 12)]
    targets, obs = {}, []
    for inp in truth:
        emu.step(inp)
        targets[emu.vi_count] = ram_obs(g)
        obs.append(ram_obs(g))
    params = S.Params(beam=1, lookahead=1, turning=False, joint_button_sets=0, press_c=False)
    rp = R.RepairParams(threshold=0.2, back=6, beyond=2, beam_mult=2, look_mult=2,
                        popsize=6, generations=3, max_repairs=2, cooldown=2)

    def make_runner(p, st):
        return S.LocalRunner(emu, "ram", targets, p, st)

    inputs, logs, repairs, evals = R.search(make_runner, emu, start, len(truth), params, rp)
    assert len(inputs) == len(truth) and evals > 0 and len(logs) >= len(truth)

    def err(inps):
        emu.load_state(start)
        e = 0.0
        for v, o in zip(inps, obs):
            emu.set_input(int(v))
            emu.advance_poll()
            e += float(np.linalg.norm(ram_obs(g)[:3] - o[:3]))
        return e

    with make_runner(params, start) as runner:
        plain = S.run(runner, start, GameplayHasher(emu.rdram, timing=False)(), len(truth), params)
    assert err(inputs) <= err(plain.best.inputs()) + 1e-6
    for r in repairs:
        assert r.start < r.end and r.chosen in ("old", "level1", "level2")


def test_desync_threshold_relative_trigger():
    """Pixel scorer: steady floor ~5, then a jump -> fires; not armed without history;
    the RAM scorer (relative=None) keeps the absolute threshold."""
    from tasx.repair import RepairParams, desync_threshold
    rng = np.random.default_rng(0)
    rp = RepairParams(relative=3.0)
    floor = list(5 + rng.normal(0, 0.5, 40))
    trig = desync_threshold(floor, rp)
    assert 13 < trig < 17
    assert np.mean([5.2, 4.9, 5.4]) < trig          # in sync: quiet
    assert np.mean([21.0, 30.0, 40.0]) > trig        # derailed: fires
    assert desync_threshold(floor[:5], rp) == float("inf")
    assert desync_threshold([0.0] * 40, rp) == rp.abs_min   # same plugin: floor 0 -> absolute minimum
    assert desync_threshold(floor, RepairParams()) == 0.5    # RAM scorer: unchanged


def test_desync_threshold_ignores_a_slow_creep():
    """A derailment that creeps up must not drag the baseline with it."""
    from tasx.repair import RepairParams, desync_threshold
    rp = RepairParams(relative=3.0)
    history = [5.0] * 200 + list(np.linspace(5, 20, 40))
    trig = desync_threshold(history, rp)
    assert abs(trig - 15.0) < 0.5
    assert np.mean([21.0, 22.0, 23.0]) > trig
