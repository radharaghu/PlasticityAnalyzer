"""Protocol registry: induction protocols described as data, not code.

LTP, LTD and tagging experiments differ in how plasticity is *induced*, but the
*analysis* is the same (see ``timecourse``). So each protocol is a small
record here; adding one means adding an entry, not a new module.

Field-recording conventions follow the synaptic tagging literature (e.g. Frey &
Morris 1997; Sajikumar & Frey 2004). Labs vary, so every field can be overridden
by registering a custom protocol.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    name: str
    description: str
    pulse_hz: float            # frequency within a train / burst
    pulses_per_train: int
    n_trains: int = 1
    train_interval_s: float = 0.0
    burst_hz: float | None = None   # for patterned (theta-burst) protocols
    bursts_per_train: int = 1
    expected: str = "LTP"           # "LTP" or "LTD"
    expected_phase: str = "early"   # "early" (decays in 2–3 h) or "late" (protein-synthesis dependent)

    @property
    def total_pulses(self) -> int:
        return self.pulses_per_train * self.bursts_per_train * self.n_trains


_REGISTRY: dict[str, Protocol] = {}


def register(p: Protocol, overwrite: bool = False) -> Protocol:
    if p.name in _REGISTRY and not overwrite:
        raise KeyError(f"protocol {p.name!r} already registered")
    _REGISTRY[p.name] = p
    return p


def get(name: str) -> Protocol:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown protocol {name!r}; known: {', '.join(sorted(_REGISTRY))}") from None


def available() -> list[str]:
    return sorted(_REGISTRY)


for _p in (
    Protocol("weak_tetanus", "WTET: one 100 Hz train of 21 pulses", 100, 21,
             expected="LTP", expected_phase="early"),
    Protocol("strong_tetanus", "STET: three 100 Hz trains of 100 pulses, 10 min apart", 100, 100,
             n_trains=3, train_interval_s=600, expected="LTP", expected_phase="late"),
    Protocol("single_tetanus", "one 100 Hz train of 100 pulses (1 s)", 100, 100,
             expected="LTP", expected_phase="early"),
    Protocol("theta_burst", "TBS: 10 bursts of 4 pulses at 100 Hz, bursts at 5 Hz", 100, 4,
             burst_hz=5, bursts_per_train=10, expected="LTP", expected_phase="early"),
    Protocol("lfs", "LFS: 900 pulses at 1 Hz", 1, 900,
             expected="LTD", expected_phase="early"),
    Protocol("weak_lfs", "WLFS: 900 pulses at 1 Hz (tagging-literature weak LTD)", 1, 900,
             expected="LTD", expected_phase="early"),
    Protocol("strong_lfs", "SLFS: 900 bursts of 3 pulses at 20 Hz, bursts at 1 Hz", 20, 3,
             burst_hz=1, bursts_per_train=900, expected="LTD", expected_phase="late"),
):
    register(_p)
