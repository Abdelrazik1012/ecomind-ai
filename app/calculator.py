"""Deterministic carbon-footprint calculator.

Design rule: the language model never performs arithmetic in this project. Every
number that reaches the user is produced here by plain, reproducible Python, so
the same inputs always give the same output and the result can be audited by
hand.

The emission factors below are *illustrative* averages, chosen so the project
can be graded without a commercial emissions database. They are documented in
``docs/DESIGN_DECISIONS.md``; a real deployment would replace them with
country-specific, year-specific factors (for Egypt, for example, the grid factor
is published yearly by the electricity ministry).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Emission factors (kg CO2e per unit of activity)
# ---------------------------------------------------------------------------
#: Grid electricity: 0.45 kg CO2e per kWh. A mid-range figure for a grid with a
#: mix of natural gas, oil and some renewables; real grids range roughly
#: 0.05-0.90 kg CO2e/kWh.
ELECTRICITY_FACTOR_KG_PER_KWH = 0.45

#: Average petrol passenger car: 0.192 kg CO2e per km (roughly 8 L/100 km,
#: including a small well-to-tank allowance). Excludes flights and shared travel.
CAR_FACTOR_KG_PER_KM = 0.192

#: Mixed household waste sent to landfill: 0.58 kg CO2e per kg of waste,
#: dominated by methane from food and paper waste.
WASTE_FACTOR_KG_PER_KG = 0.58

#: Illustrative global average annual footprint per person, used only to give
#: the monthly total some scale. Clearly labelled as a comparison, never as the
#: user's own data.
REFERENCE_ANNUAL_KG_PER_PERSON = 4700.0

#: Sanity bounds. They stop obvious typos (for example a monthly electricity
#: value entered in Wh instead of kWh) from producing absurd reports.
MAX_ELECTRICITY_KWH = 100_000.0
MAX_CAR_KM = 100_000.0
MAX_WASTE_KG = 100_000.0


class CarbonActivity(BaseModel):
    """Validated monthly activity inputs.

    Pydantic performs the validation once, at the API boundary, and the same
    model is reused by the agent, so negative or non-finite values can never
    reach the arithmetic.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    electricity_kwh: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_ELECTRICITY_KWH,
        description="Monthly household electricity consumption in kWh.",
    )
    car_km: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_CAR_KM,
        description="Monthly distance travelled by private petrol car, in km.",
    )
    waste_kg: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_WASTE_KG,
        description="Monthly household waste sent to landfill, in kg.",
    )


@dataclass(frozen=True)
class FootprintBreakdown:
    """Result of one footprint calculation, including per-category detail."""

    electricity_kwh: float
    car_km: float
    waste_kg: float
    electricity_kg: float
    transport_kg: float
    waste_co2e_kg: float

    @property
    def total_kg(self) -> float:
        """Total estimated monthly emissions in kg CO2e."""
        return round(self.electricity_kg + self.transport_kg + self.waste_co2e_kg, 3)

    @property
    def annual_total_kg(self) -> float:
        """The same monthly total projected over twelve months."""
        return round(self.total_kg * 12, 3)

    @property
    def categories(self) -> Mapping[str, float]:
        """Per-category emissions keyed by user-facing category name."""
        return {
            "Electricity": self.electricity_kg,
            "Transport": self.transport_kg,
            "Waste": self.waste_co2e_kg,
        }

    @property
    def shares(self) -> Mapping[str, float]:
        """Each category's share of the total, between 0 and 1.

        When nothing was entered every share is 0.0 rather than an error, which
        keeps the UI and the API free of special cases.
        """
        total = self.total_kg
        if total <= 0:
            return {name: 0.0 for name in self.categories}
        return {
            name: round(value / total, 4) for name, value in self.categories.items()
        }

    @property
    def highest_category(self) -> str:
        """Category with the largest contribution, or ``"None"`` for zero activity."""
        if self.total_kg <= 0:
            return "None"
        # max() on the dict keeps insertion order for ties: Electricity first.
        return max(self.categories.items(), key=lambda item: item[1])[0]

    @property
    def is_zero_activity(self) -> bool:
        return self.total_kg <= 0

    @property
    def comparison_to_reference(self) -> float | None:
        """Annual total as a multiple of the illustrative per-person average.

        Returns ``None`` when no activity was entered, so callers can hide the
        comparison instead of printing a meaningless zero.
        """
        if self.annual_total_kg <= 0:
            return None
        return round(self.annual_total_kg / REFERENCE_ANNUAL_KG_PER_PERSON, 2)

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly representation used by the API and the database."""
        return {
            "inputs": {
                "electricity_kwh": round(self.electricity_kwh, 3),
                "car_km": round(self.car_km, 3),
                "waste_kg": round(self.waste_kg, 3),
            },
            "electricity_kg": round(self.electricity_kg, 3),
            "transport_kg": round(self.transport_kg, 3),
            "waste_co2e_kg": round(self.waste_co2e_kg, 3),
            "total_kg": self.total_kg,
            "annual_total_kg": self.annual_total_kg,
            "highest_category": self.highest_category,
            "shares": dict(self.shares),
        }


def _validate_non_negative(name: str, value: float) -> float:
    """Reject negative, non-numeric and non-finite inputs with a clear message."""
    if isinstance(value, bool):  # bool is a subclass of int; reject it explicitly
        raise ValueError(f"{name} must be a number, not a boolean")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    if numeric < 0:
        raise ValueError(f"{name} cannot be negative (received {numeric})")
    return numeric


def calculate_footprint(
    electricity_kwh: float = 0.0,
    car_km: float = 0.0,
    waste_kg: float = 0.0,
) -> FootprintBreakdown:
    """Estimate monthly emissions from household activity.

    Args:
        electricity_kwh: Monthly electricity use in kilowatt-hours.
        car_km: Monthly distance driven in a private petrol car, in kilometres.
        waste_kg: Monthly household waste sent to landfill, in kilograms.

    Returns:
        A :class:`FootprintBreakdown` with per-category and total emissions.

    Raises:
        ValueError: If any input is negative, non-numeric or not finite.

    Example:
        >>> result = calculate_footprint(electricity_kwh=300, car_km=500, waste_kg=40)
        >>> result.total_kg
        254.2
    """
    electricity = _validate_non_negative("electricity_kwh", electricity_kwh)
    distance = _validate_non_negative("car_km", car_km)
    waste = _validate_non_negative("waste_kg", waste_kg)

    if electricity > MAX_ELECTRICITY_KWH:
        raise ValueError(
            f"electricity_kwh is unreasonably large (max {MAX_ELECTRICITY_KWH:,.0f})"
        )
    if distance > MAX_CAR_KM:
        raise ValueError(f"car_km is unreasonably large (max {MAX_CAR_KM:,.0f})")
    if waste > MAX_WASTE_KG:
        raise ValueError(f"waste_kg is unreasonably large (max {MAX_WASTE_KG:,.0f})")

    return FootprintBreakdown(
        electricity_kwh=electricity,
        car_km=distance,
        waste_kg=waste,
        electricity_kg=round(electricity * ELECTRICITY_FACTOR_KG_PER_KWH, 3),
        transport_kg=round(distance * CAR_FACTOR_KG_PER_KM, 3),
        waste_co2e_kg=round(waste * WASTE_FACTOR_KG_PER_KG, 3),
    )


def footprint_from_activity(activity: CarbonActivity) -> FootprintBreakdown:
    """Convenience wrapper so the agent can pass a validated model directly."""
    return calculate_footprint(
        electricity_kwh=activity.electricity_kwh,
        car_km=activity.car_km,
        waste_kg=activity.waste_kg,
    )
