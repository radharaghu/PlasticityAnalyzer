"""A minimal synaptic tagging and capture (STC) model.

The idea (Frey & Morris 1997): LTP induction sets a local, decaying *tag* at
the stimulated synapses. Only strong induction also triggers synthesis of
cell-wide *plasticity-related proteins* (PRPs). Wherever a tag and PRPs
overlap in time, the synapse *captures* PRPs and its potentiation becomes
long-lasting (late LTP). A weak input on its own gives only early LTP, which
decays within 2–3 h; paired with a strong input on another pathway inside the
right time window, it is maintained.

This module is a phenomenological sketch in the spirit of tag–trigger–
consolidation models (Clopath et al. 2008), not a fit to any one dataset.
Parameters are chosen so the qualitative windows match the literature: weak
before strong works up to ~30–60 min apart, strong before weak up to ~1–2 h,
and a protein-synthesis inhibitor around the strong induction prevents capture.

State per pathway, on a time grid in minutes (Euler integration):

    tag      dT/dt = -T / tau_tag,         T := 1 at every induction
    PRPs     dP/dt = drive(t) - P / tau_prp, drive from strong inductions,
             blocked while a protein-synthesis inhibitor is present
    exposure X(t) = integral of T * P         (tag and PRPs overlapping)
    late     L = h(X / X_ref)                  h = Hill function, threshold x50
    early    e(t)  = exp(-(t - t_ind) / tau_early)

X_ref is the exposure a strong induction gives its own pathway, so a strong
pathway consolidates fully and a weak one consolidates only if its tag
overlaps enough PRPs. The threshold makes capture fail sharply, as observed,
instead of fading slowly.

    expressed potentiation (%) = 100 + amplitude * (e + (1 - e) * L)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CaptureParams:
    tau_tag: float = 50.0         # min, tag lifetime
    tau_synth: float = 15.0       # min, duration of PRP synthesis after strong induction
    tau_prp: float = 70.0         # min, PRP decay
    x50: float = 0.30             # exposure (relative to a strong pathway's own) for half capture
    hill_n: float = 4.0           # steepness of the capture threshold
    tau_early: float = 60.0       # min, decay of early LTP
    amp_weak: float = 45.0        # % potentiation expressed by weak induction
    amp_strong: float = 65.0      # % potentiation expressed by strong induction
    dt: float = 0.25              # min, integration step


@dataclass(frozen=True)
class Induction:
    time_min: float
    pathway: str
    strength: str  # "weak" or "strong"

    def __post_init__(self):
        if self.strength not in ("weak", "strong"):
            raise ValueError("strength must be 'weak' or 'strong'")


def _prp_trace(t, drive, p: CaptureParams):
    prp = np.zeros_like(t)
    for k in range(1, t.size):
        prp[k] = prp[k - 1] + p.dt * (drive[k - 1] - prp[k - 1] / p.tau_prp)
    return prp


def _reference(p: CaptureParams):
    """(drive gain so one strong induction peaks PRPs at 1, its own pathway's exposure)."""
    t = np.arange(0, 10 * max(p.tau_synth, p.tau_prp, p.tau_tag), p.dt)
    prp = _prp_trace(t, np.exp(-t / p.tau_synth), p)
    gain = 1.0 / prp.max()
    exposure = float(np.sum(np.exp(-t / p.tau_tag) * prp * gain) * p.dt)
    return gain, exposure


def _hill(x, x50, n):
    x = np.maximum(x, 0.0)
    return x ** n / (x ** n + x50 ** n)


def simulate(inductions, t_end: float, blockers=(), params: CaptureParams = CaptureParams(),
             t_start: float = 0.0):
    """Simulate expressed potentiation (%) per pathway.

    ``blockers`` is a list of (start, end) minutes during which protein
    synthesis is inhibited (e.g. anisomycin). Returns (times, {pathway: dict})
    where each dict has arrays 'percent', 'tag', 'late', 'early' and the shared
    'prp' under the key '_prp'.
    """
    p = params
    t = np.arange(t_start, t_end + p.dt / 2, p.dt)
    pathways = sorted({i.pathway for i in inductions})
    gain, x_ref = _reference(p)

    blocked = np.zeros_like(t, dtype=bool)
    for a, b in blockers:
        blocked |= (t >= a) & (t < b)

    strong_times = [i.time_min for i in inductions if i.strength == "strong"]
    drive = np.zeros_like(t)
    for ts in strong_times:
        after = t >= ts
        drive[after] += gain * np.exp(-(t[after] - ts) / p.tau_synth)
    drive[blocked] = 0.0

    prp = _prp_trace(t, drive, p)

    out = {"_prp": prp}
    for pw in pathways:
        own = sorted((i for i in inductions if i.pathway == pw), key=lambda i: i.time_min)
        amp = p.amp_strong if any(i.strength == "strong" for i in own) else p.amp_weak
        tag = np.zeros_like(t)
        early = np.zeros_like(t)
        for i in own:
            after = t >= i.time_min
            tag[after] = np.maximum(tag[after], np.exp(-(t[after] - i.time_min) / p.tau_tag))
            early[after] = np.maximum(early[after], np.exp(-(t[after] - i.time_min) / p.tau_early))
        exposure = np.cumsum(tag * prp) * p.dt
        late = _hill(exposure / x_ref, p.x50, p.hill_n)
        percent = 100.0 + amp * (early + (1.0 - early) * late)
        out[pw] = {"percent": percent, "tag": tag, "late": late, "early": early}
    return t, out


def capture_window(intervals_min, params: CaptureParams = CaptureParams(),
                   blocker: tuple[float, float] | None = None, follow_min: float = 240.0):
    """Late-LTP fraction captured by a weak pathway vs the weak–strong interval.

    ``interval = t_strong - t_weak``: positive means weak *before* strong.
    ``blocker`` is (start, end) relative to the strong induction.
    Returns an array of late fractions (0 = no capture, 1 = full capture),
    read ``follow_min`` after the later of the two inductions.
    """
    fractions = []
    for dt_ws in np.atleast_1d(intervals_min):
        t_weak, t_strong = 0.0, float(dt_ws)
        t0 = min(t_weak, t_strong)
        end = max(t_weak, t_strong) + follow_min
        blk = [] if blocker is None else [(t_strong + blocker[0], t_strong + blocker[1])]
        t, out = simulate([Induction(t_weak, "weak", "weak"),
                           Induction(t_strong, "strong", "strong")],
                          t_end=end, blockers=blk, params=params, t_start=t0)
        fractions.append(out["weak"]["late"][-1])
    return np.array(fractions)
