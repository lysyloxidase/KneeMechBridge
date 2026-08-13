"""Representative mean peak tibiofemoral loads from the review's Table 1."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class ActivityLoad:
    """A cohort-level load scenario, not an individual native-knee prediction."""

    key: str
    label: str
    mean_peak_force_percent_bw: float
    limitation: str
    provenance: str = "Kutzner et al. (2010), instrumented TKR telemetry in five subjects"
    reference_id: str = "kutzner_et_al_2010"
    source_doi: str = "10.1016/j.jbiomech.2010.03.046"
    population: str = "small arthroplasty cohort"
    uncertainty: str = "group mean only; subject-level dispersion is not encoded"

    def __post_init__(self) -> None:
        if not self.key or not self.label:
            raise ValueError("activity key and label must be non-empty")
        if not all(
            (
                self.provenance,
                self.reference_id,
                self.source_doi,
                self.population,
                self.uncertainty,
                self.limitation,
            )
        ):
            raise ValueError("activity provenance and interpretation fields must be non-empty")
        if not self.source_doi.startswith("10."):
            raise ValueError("activity source_doi must be a DOI")
        if not math.isfinite(self.mean_peak_force_percent_bw):
            raise ValueError("activity load must be finite")
        if self.mean_peak_force_percent_bw < 0:
            raise ValueError("activity load must be non-negative")

    @property
    def body_weight_multiplier(self) -> float:
        return self.mean_peak_force_percent_bw / 100.0

    @property
    def source_url(self) -> str:
        return f"https://doi.org/{self.source_doi}"


ACTIVITY_LOADS: Mapping[str, ActivityLoad] = MappingProxyType(
    {
        "stair_descent": ActivityLoad(
            "stair_descent",
            "Stair descent",
            346.0,
            "High demand; cadence, handrail use and implant geometry affect the peak.",
        ),
        "stair_ascent": ActivityLoad(
            "stair_ascent",
            "Stair ascent",
            316.0,
            "Strongly influenced by quadriceps force and co-contraction.",
        ),
        "level_walking": ActivityLoad(
            "level_walking",
            "Level walking",
            261.0,
            "Two stance-phase peaks; speed and individual strategy vary.",
        ),
        "one_leg_stance": ActivityLoad(
            "one_leg_stance",
            "One-leg stance",
            259.0,
            "Balance strategy and frontal-plane moment influence load sharing.",
        ),
        "deep_knee_bend": ActivityLoad(
            "deep_knee_bend",
            "Deep knee bend",
            253.0,
            "Flexion angle and support strategy influence contact location.",
        ),
        "sit_to_stand": ActivityLoad(
            "sit_to_stand",
            "Sit-to-stand",
            246.0,
            "Seat height and forward trunk inclination change the demand.",
        ),
        "stand_to_sit": ActivityLoad(
            "stand_to_sit",
            "Stand-to-sit",
            225.0,
            "Eccentric control and movement speed are relevant.",
        ),
        "two_leg_stance": ActivityLoad(
            "two_leg_stance",
            "Two-leg stance",
            107.0,
            "Static value; medial-lateral distribution remains subject specific.",
        ),
    }
)
