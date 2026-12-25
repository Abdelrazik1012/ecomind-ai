"""Tests for the deterministic carbon-footprint calculator."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.calculator import (
    CAR_FACTOR_KG_PER_KM,
    ELECTRICITY_FACTOR_KG_PER_KWH,
    WASTE_FACTOR_KG_PER_KG,
    CarbonActivity,
    calculate_footprint,
    footprint_from_activity,
)


# ---------------------------------------------------------------------------
# Factors and single-category maths
# ---------------------------------------------------------------------------
def test_electricity_only():
    result = calculate_footprint(electricity_kwh=100)
    assert result.electricity_kg == pytest.approx(100 * ELECTRICITY_FACTOR_KG_PER_KWH)
    assert result.transport_kg == 0
    assert result.waste_co2e_kg == 0
    assert result.total_kg == pytest.approx(45.0)


def test_transport_only():
    result = calculate_footprint(car_km=100)
    assert result.transport_kg == pytest.approx(100 * CAR_FACTOR_KG_PER_KM)
    assert result.total_kg == pytest.approx(19.2)


def test_waste_only():
    result = calculate_footprint(waste_kg=100)
    assert result.waste_co2e_kg == pytest.approx(100 * WASTE_FACTOR_KG_PER_KG)
    assert result.total_kg == pytest.approx(58.0)


def test_combined_total_is_the_sum_of_categories():
    result = calculate_footprint(electricity_kwh=300, car_km=450, waste_kg=30)
    assert result.electricity_kg == pytest.approx(135.0)
    assert result.transport_kg == pytest.approx(86.4)
    assert result.waste_co2e_kg == pytest.approx(17.4)
    assert result.total_kg == pytest.approx(238.8)
    assert result.total_kg == pytest.approx(
        result.electricity_kg + result.transport_kg + result.waste_co2e_kg
    )


def test_annual_total_is_twelve_months():
    result = calculate_footprint(electricity_kwh=100)
    assert result.annual_total_kg == pytest.approx(result.total_kg * 12)


def test_shares_sum_to_one():
    result = calculate_footprint(electricity_kwh=300, car_km=450, waste_kg=30)
    assert sum(result.shares.values()) == pytest.approx(1.0, abs=1e-3)


def test_highest_category_is_the_largest_contributor():
    result = calculate_footprint(electricity_kwh=300, car_km=450, waste_kg=30)
    assert result.highest_category == "Electricity"

    transport_heavy = calculate_footprint(electricity_kwh=10, car_km=2000, waste_kg=5)
    assert transport_heavy.highest_category == "Transport"

    waste_heavy = calculate_footprint(electricity_kwh=0, car_km=0, waste_kg=500)
    assert waste_heavy.highest_category == "Waste"


def test_inputs_are_echoed_in_the_result():
    result = calculate_footprint(electricity_kwh=12.5, car_km=7.25, waste_kg=3.0)
    assert result.electricity_kwh == pytest.approx(12.5)
    assert result.car_km == pytest.approx(7.25)
    assert result.waste_kg == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Zero activity
# ---------------------------------------------------------------------------
def test_zero_activity_returns_zero_everywhere():
    result = calculate_footprint()
    assert result.total_kg == 0
    assert result.electricity_kg == 0
    assert result.transport_kg == 0
    assert result.waste_co2e_kg == 0
    assert result.highest_category == "None"
    assert result.is_zero_activity is True
    assert result.shares == {"Electricity": 0.0, "Transport": 0.0, "Waste": 0.0}
    assert result.comparison_to_reference is None


def test_zero_activity_to_dict_is_serialisable():
    payload = calculate_footprint().to_dict()
    assert payload["total_kg"] == 0
    assert payload["highest_category"] == "None"
    assert payload["inputs"] == {"electricity_kwh": 0.0, "car_km": 0.0, "waste_kg": 0.0}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"electricity_kwh": -1},
        {"car_km": -0.5},
        {"waste_kg": -10},
        {"electricity_kwh": -1, "car_km": 100, "waste_kg": 10},
    ],
)
def test_negative_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_footprint(**kwargs)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_non_finite_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        calculate_footprint(electricity_kwh=bad)


def test_non_numeric_input_is_rejected():
    with pytest.raises(ValueError, match="must be a number"):
        calculate_footprint(car_km="a lot")  # type: ignore[arg-type]


def test_boolean_input_is_rejected():
    with pytest.raises(ValueError, match="boolean"):
        calculate_footprint(waste_kg=True)  # type: ignore[arg-type]


def test_unreasonably_large_values_are_rejected():
    with pytest.raises(ValueError, match="unreasonably large"):
        calculate_footprint(electricity_kwh=10_000_000)


# ---------------------------------------------------------------------------
# Pydantic model used by the API and the UI
# ---------------------------------------------------------------------------
def test_activity_model_defaults_to_zero():
    activity = CarbonActivity()
    assert activity.electricity_kwh == 0
    assert activity.car_km == 0
    assert activity.waste_kg == 0


def test_activity_model_rejects_negative_values():
    with pytest.raises(ValidationError):
        CarbonActivity(electricity_kwh=-5)
    with pytest.raises(ValidationError):
        CarbonActivity(car_km=-1)
    with pytest.raises(ValidationError):
        CarbonActivity(waste_kg=-0.1)


def test_activity_model_rejects_infinite_values():
    with pytest.raises(ValidationError):
        CarbonActivity(electricity_kwh=float("inf"))


def test_footprint_from_activity_matches_direct_calculation():
    activity = CarbonActivity(electricity_kwh=120, car_km=80, waste_kg=15)
    from_model = footprint_from_activity(activity)
    direct = calculate_footprint(120, 80, 15)
    assert from_model.total_kg == direct.total_kg


# ---------------------------------------------------------------------------
# Serialisation contract
# ---------------------------------------------------------------------------
def test_to_dict_contains_every_field_the_api_documents():
    payload = calculate_footprint(300, 450, 30).to_dict()
    assert set(payload) == {
        "inputs",
        "electricity_kg",
        "transport_kg",
        "waste_co2e_kg",
        "total_kg",
        "annual_total_kg",
        "highest_category",
        "shares",
    }
    assert payload["total_kg"] == pytest.approx(238.8)


def test_factors_are_positive_and_documented():
    # The factors are illustrative constants; this guards against a typo that
    # would silently zero out an entire category.
    assert 0.05 < ELECTRICITY_FACTOR_KG_PER_KWH < 1.0
    assert 0.05 < CAR_FACTOR_KG_PER_KM < 0.5
    assert 0.1 < WASTE_FACTOR_KG_PER_KG < 1.5
