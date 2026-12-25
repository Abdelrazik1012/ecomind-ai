"""Tests for the rule-based recommendation generator."""

from __future__ import annotations

import pytest

from app.calculator import calculate_footprint
from app.recommendations import (
    COST_INVEST,
    COST_LOW,
    COST_NONE,
    RecommendationGenerator,
)

ALLOWED_COSTS = {COST_NONE, COST_LOW, COST_INVEST}


@pytest.fixture
def generator() -> RecommendationGenerator:
    return RecommendationGenerator()


def test_recommendations_start_with_the_largest_category(generator):
    # A question with no topic keywords, so the ordering is purely footprint-led.
    footprint = calculate_footprint(electricity_kwh=800, car_km=50, waste_kg=5)
    recommendations = generator.generate(footprint, "What should I do?")

    assert recommendations
    assert recommendations[0].category == "Electricity"
    assert recommendations[0].title


def test_transport_led_footprint_gets_transport_advice(generator):
    footprint = calculate_footprint(electricity_kwh=10, car_km=3000, waste_kg=2)
    recommendations = generator.generate(footprint, "")
    assert recommendations[0].category == "Transport"


def test_second_category_is_covered_too(generator):
    footprint = calculate_footprint(electricity_kwh=600, car_km=900, waste_kg=40)
    categories = {item.category for item in generator.generate(footprint, "", limit=6)}
    assert {"Electricity", "Transport"} <= categories


def test_question_topic_is_answered_first(generator):
    footprint = calculate_footprint(electricity_kwh=300, car_km=0, waste_kg=0)
    recommendations = generator.generate(
        footprint, "How can I save water in the bathroom?"
    )
    assert recommendations[0].category == "Water"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How do I start composting food scraps?", "Waste"),
        ("What goes in the recycling bin?", "Waste"),
        ("Should I buy an electric car?", "Transport"),
        ("How can I insulate a water heater?", "Electricity"),
        ("Is a plant-based diet better?", "Food"),
        ("How do I fix a leaking toilet?", "Water"),
        ("What is my carbon footprint?", None),
    ],
)
def test_topic_routing(generator, question, expected):
    tips = generator._topic_tips(question)
    actual = tips[0].category if tips else None
    assert actual == expected


def test_every_recommendation_is_actionable_and_labelled(generator):
    footprint = calculate_footprint(electricity_kwh=500, car_km=800, waste_kg=60)
    for item in generator.generate(footprint, "How can I reduce my impact?", limit=8):
        assert item.title and item.detail
        assert len(item.detail) > 40
        assert item.cost in ALLOWED_COSTS
        assert item.est_saving


def test_there_is_always_a_no_cost_option(generator):
    footprint = calculate_footprint(electricity_kwh=500, car_km=800, waste_kg=60)
    recommendations = generator.generate(footprint, "", limit=4)
    assert any(item.cost == COST_NONE for item in recommendations)


def test_limit_is_respected(generator):
    footprint = calculate_footprint(electricity_kwh=500, car_km=800, waste_kg=60)
    assert len(generator.generate(footprint, "", limit=2)) == 2
    assert generator.generate(footprint, "", limit=0) == []


def test_no_duplicate_titles(generator):
    footprint = calculate_footprint(electricity_kwh=500, car_km=800, waste_kg=60)
    titles = [item.title for item in generator.generate(footprint, "compost", limit=10)]
    assert len(titles) == len(set(titles))


def test_zero_activity_returns_starting_advice(generator):
    recommendations = generator.generate(calculate_footprint(), "")
    assert recommendations
    assert recommendations[0].category == "Getting started"


def test_higher_usage_unlocks_deeper_actions(generator):
    low = generator.generate(calculate_footprint(electricity_kwh=50), "", limit=2)
    high = generator.generate(calculate_footprint(electricity_kwh=400), "", limit=2)
    assert [item.title for item in low] != [item.title for item in high]


def test_to_dict_is_json_ready(generator):
    payload = generator.generate(calculate_footprint(electricity_kwh=100), "", 1)[0].to_dict()
    assert set(payload) == {"category", "title", "detail", "cost", "est_saving"}
    assert all(isinstance(value, str) for value in payload.values())
