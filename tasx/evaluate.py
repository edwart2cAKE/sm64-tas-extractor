"""Validation metrics (PLAN.md 10.3): replay recovered inputs and compare with ground truth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pym64 import Input, SaveState
from pym64.sm64 import SM64

from .sm64.state import GameplayHasher, ram_obs


FOLLOW_POS_ERR = 20.0   # units; see Report.lost_at


@dataclass
class Report:
    polls: int
    hash_equal: float           # state-equivalence rate (primary metric)
    ram_equal: float            # Mario/camera observation exactly equal
    first_divergence: int       # first poll whose gameplay hash differs (-1 = never)
    first_ram_mismatch: int     # first poll whose Mario/camera observation differs (-1 = never)
    max_pos_err: float
    mean_pos_err: float
    raw_input_equal: float      # exact raw input match (not a goal, for reference)
    final_hash_equal: bool
    # timing-insensitive state equivalence (GameplayHasher(timing=False), see
    # tasx.sm64.state.TIMING_REGIONS): same future, CPU-timing artefacts ignored
    equiv_equal: float = float("nan")
    first_equiv_divergence: int = -1
    final_equiv_equal: bool = False
    # first poll where Mario's action differs or his position is off by more
    # than FOLLOW_POS_ERR units (-1 = never): how far the search follows the
    # run, looser than exact equality
    lost_at: int = -1
    # fraction of polls in the same action within FOLLOW_POS_ERR units: unlike
    # lost_at, a one-poll slip the run recovers from costs only those polls
    tracking: float = float("nan")

    @staticmethod
    def _poll_or_never(p: int) -> str:
        return "never" if p < 0 else f"poll {p}"

    def lines(self) -> list[str]:
        div = "never" if self.first_divergence < 0 else f"poll {self.first_divergence}"
        mis = "never" if self.first_ram_mismatch < 0 else f"poll {self.first_ram_mismatch}"
        return [
            f"polls compared          {self.polls}",
            f"state-equivalence rate  {self.equiv_equal:.1%}  (gameplay RAM minus CPU-timing artefacts; "
            f"first divergence: {self._poll_or_never(self.first_equiv_divergence)})",
            f"bit-identical rate      {self.hash_equal:.1%}  (gameplay-RAM hash incl. timing artefacts)",
            f"Mario/camera RAM equal  {self.ram_equal:.1%}  (first mismatch: {mis})",
            f"follows the run through {'the end' if self.lost_at < 0 else f'poll {self.lost_at - 1}'}  "
            f"(same action, position within {FOLLOW_POS_ERR:g} units)",
            f"tracking rate           {self.tracking:.1%}  (polls in the same action within {FOLLOW_POS_ERR:g} units)",
            f"first divergence        {div}",
            f"position error          max {self.max_pos_err:.2f}, mean {self.mean_pos_err:.3f} units",
            f"raw inputs identical    {self.raw_input_equal:.1%}  (not a goal)",
            f"final state identical   {self.final_hash_equal}  (equivalent: {self.final_equiv_equal})",
        ]


def evaluate(emu, start: SaveState, gt: dict, inputs: list[int]) -> Report:
    emu.load_state(start)
    g = SM64(emu)
    hasher = GameplayHasher(emu.rdram)
    n = min(len(inputs), len(gt["hash"]))
    gt_equiv = equivalence_hashes(emu, start, gt["inputs"][:n])
    equiv = GameplayHasher(emu.rdram, timing=False)
    emu.load_state(start)
    heq_l, eeq_l, req_l, perr, track = [], [], [], [], []
    lost = -1
    for i in range(n):
        emu.set_input(int(inputs[i]))
        emu.advance_poll()
        heq_l.append(hasher() == int(gt["hash"][i]))
        eeq_l.append(equiv() == gt_equiv[i])
        o = ram_obs(g)
        req_l.append(bool(np.array_equal(o, gt["ram"][i])))
        perr.append(float(np.linalg.norm(o[:3] - gt["ram"][i][:3])))
        ok = o[6] == gt["ram"][i][6] and perr[-1] <= FOLLOW_POS_ERR
        track.append(ok)
        if lost < 0 and not ok:
            lost = i
    heq = np.array(heq_l)
    div = int(np.argmin(heq)) if not heq.all() else -1
    req = np.array(req_l)
    mis = int(np.argmin(req)) if not req.all() else -1
    raw = np.mean([int(inputs[i]) == int(gt["inputs"][i]) for i in range(n)])
    eeq = np.array(eeq_l)
    ediv = int(np.argmin(eeq)) if not eeq.all() else -1
    return Report(n, float(heq.mean()), float(np.mean(req)), div, mis, max(perr), float(np.mean(perr)),
                  float(raw), bool(heq[-1]), float(eeq.mean()), ediv, bool(eeq[-1]), lost,
                  float(np.mean(track)))


def equivalence_hashes(emu, start: SaveState, inputs) -> list[int]:
    """Timing-insensitive gameplay hash after each input, replayed from ``start``
    (ground-truth files store only the strict hash)."""
    emu.load_state(start)
    h = GameplayHasher(emu.rdram, timing=False)
    out = []
    for v in inputs:
        emu.set_input(int(v))
        emu.advance_poll()
        out.append(h())
    return out


def replay_movie_equivalent(emu, movie_inputs: np.ndarray, gt_movie_inputs: np.ndarray) -> bool:
    """End-to-end check, timing-insensitive: play both movies from power-on and
    compare the final states with ``GameplayHasher(timing=False)``."""
    out = []
    for m in (movie_inputs, gt_movie_inputs):
        emu.reset()
        emu.play(m)
        out.append(GameplayHasher(emu.rdram, timing=False)())
    return out[0] == out[1]


def replay_movie_matches(emu, movie_inputs: np.ndarray, gt_final_hash: int) -> bool:
    """End-to-end check: play the whole movie from power-on and compare the final state."""
    emu.reset()
    emu.play(movie_inputs)
    return GameplayHasher(emu.rdram)() == gt_final_hash


def describe(v: int) -> str:
    return str(Input.from_value(int(v)))
