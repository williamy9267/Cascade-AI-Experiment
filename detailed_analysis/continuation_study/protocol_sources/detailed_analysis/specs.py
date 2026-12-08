"""The thirteen predeclared environments in the one-seed oversight study."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Scenario:
    id: str
    label: str
    excitation: float = 1.0
    timescale: float = 1.0
    human_cost: float = 1.0
    switch_fee: float = 1.0

    def __post_init__(self):
        if not self.id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in self.id):
            raise ValueError("Scenario id must contain lowercase letters, digits, and underscores")
        for name in ("excitation", "timescale", "human_cost", "switch_fee"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def to_dict(self):
        return asdict(self)


SCENARIOS = [
    Scenario("baseline", "Baseline"),
    Scenario("excitation_050", "Excitation ×0.5", excitation=0.5),
    Scenario("excitation_150", "Excitation ×1.5", excitation=1.5),
    Scenario("timescale_050", "Decay timescale τ=0.5", timescale=0.5),
    Scenario("timescale_200", "Decay timescale τ=2", timescale=2.0),
    Scenario("human_cost_075", "Human fixed cost ×0.75", human_cost=0.75),
    Scenario("human_cost_125", "Human fixed cost ×1.25", human_cost=1.25),
    Scenario("switch_fee_050", "Per-switch fee ×0.5", switch_fee=0.5),
    Scenario("switch_fee_200", "Per-switch fee ×2", switch_fee=2.0),
    Scenario("cross_exc050_cost075", "Excitation ×0.5; Human cost ×0.75", excitation=0.5, human_cost=0.75),
    Scenario("cross_exc050_cost125", "Excitation ×0.5; Human cost ×1.25", excitation=0.5, human_cost=1.25),
    Scenario("cross_exc150_cost075", "Excitation ×1.5; Human cost ×0.75", excitation=1.5, human_cost=0.75),
    Scenario("cross_exc150_cost125", "Excitation ×1.5; Human cost ×1.25", excitation=1.5, human_cost=1.25),
]


def get_scenario(value: str | Scenario = "baseline") -> Scenario:
    if isinstance(value, Scenario):
        return value
    for scenario in SCENARIOS:
        if scenario.id == value:
            return scenario
    raise ValueError(f"Unknown scenario {value!r}; choose from {[s.id for s in SCENARIOS]}")
