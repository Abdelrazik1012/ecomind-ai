"""Rule-based recommendation generator.

The generator is intentionally *not* an LLM: recommendations must be stable,
testable and free to produce in Demo Mode. It ranks the user's categories by
estimated emissions and returns concrete actions for the biggest one, then the
second biggest, and adds a topic tip when the question itself names a topic
(water, food, recycling, ...).

Every action carries a cost label so the advice stays budget-conscious, and the
saving figures are described as rough ranges rather than precise promises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .calculator import FootprintBreakdown

#: Cost bands used in the UI badges.
COST_NONE = "No cost"
COST_LOW = "Low cost"
COST_INVEST = "Investment"


@dataclass(frozen=True)
class Recommendation:
    """One actionable suggestion."""

    category: str
    title: str
    detail: str
    cost: str
    est_saving: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "title": self.title,
            "detail": self.detail,
            "cost": self.cost,
            "est_saving": self.est_saving,
        }


# ---------------------------------------------------------------------------
# Tiered actions per footprint category.
# Each tuple is (minimum monthly kg CO2e for this tier, actions).
# ---------------------------------------------------------------------------
ELECTRICITY_TIERS: tuple[tuple[float, tuple[Recommendation, ...]], ...] = (
    (
        0.0,
        (
            Recommendation(
                category="Electricity",
                title="Replace the bulbs you use most with LEDs",
                detail=(
                    "Swap the five lamps that stay on longest for 9W LED bulbs. "
                    "They use about 80% less power than incandescent bulbs and "
                    "last years longer."
                ),
                cost=COST_LOW,
                est_saving="roughly 5-10% of home electricity use",
            ),
            Recommendation(
                category="Electricity",
                title="Kill standby load at the wall",
                detail=(
                    "Put the TV, router, charger and console on one power strip "
                    "and switch it off at night. Standby can be 5-10% of a "
                    "household's electricity."
                ),
                cost=COST_NONE,
                est_saving="about 5% of electricity use",
            ),
        ),
    ),
    (
        90.0,
        (
            Recommendation(
                category="Electricity",
                title="Set the air conditioner to 25-26 C",
                detail=(
                    "Every degree below 25 C adds roughly 5-8% to cooling energy. "
                    "Close curtains on sun-facing windows in the afternoon and "
                    "clean the filter monthly so the unit runs less."
                ),
                cost=COST_NONE,
                est_saving="10-20% of cooling energy",
            ),
            Recommendation(
                category="Electricity",
                title="Run the washing machine full and cold",
                detail=(
                    "Heating the water is most of a wash cycle's energy. Wash at "
                    "30 C or cold, use full loads, and dry clothes on a line "
                    "instead of a dryer when the weather allows."
                ),
                cost=COST_NONE,
                est_saving="up to 0.5 kg CO2e per wash avoided",
            ),
        ),
    ),
    (
        220.0,
        (
            Recommendation(
                category="Electricity",
                title="Find the three appliances that dominate your bill",
                detail=(
                    "Air conditioning, the water heater and an old fridge usually "
                    "account for most household electricity. A plug-in energy "
                    "meter (cheap and reusable) tells you which one to attack "
                    "first instead of guessing."
                ),
                cost=COST_LOW,
                est_saving="typically 15-25% of the bill once targeted",
            ),
            Recommendation(
                category="Electricity",
                title="Put the water heater on a timer",
                detail=(
                    "Heating water twice a day for 30-40 minutes instead of "
                    "keeping a tank hot around the clock cuts a large, invisible "
                    "load. Insulating the tank and the first metre of pipe helps "
                    "further."
                ),
                cost=COST_LOW,
                est_saving="up to 20% of water-heating energy",
            ),
        ),
    ),
)

TRANSPORT_TIERS: tuple[tuple[float, tuple[Recommendation, ...]], ...] = (
    (
        0.0,
        (
            Recommendation(
                category="Transport",
                title="Walk or cycle the short trips",
                detail=(
                    "Trips under 2 km are the easiest to replace. One such trip "
                    "skipped twice a week saves roughly 40 km of driving a month "
                    "and costs nothing."
                ),
                cost=COST_NONE,
                est_saving="about 8 kg CO2e per month",
            ),
        ),
    ),
    (
        60.0,
        (
            Recommendation(
                category="Transport",
                title="Combine errands into one loop",
                detail=(
                    "A cold engine uses noticeably more fuel. Plan the week's "
                    "errands into a single route with the farthest stop first, "
                    "and avoid short restarts."
                ),
                cost=COST_NONE,
                est_saving="5-10% of fuel use",
            ),
            Recommendation(
                category="Transport",
                title="Practise eco-driving",
                detail=(
                    "Steady speed, gentle acceleration, correct tyre pressure and "
                    "no unnecessary roof load cut fuel use without slowing you "
                    "down. Check pressure monthly at a fuel station."
                ),
                cost=COST_NONE,
                est_saving="5-15% of fuel use",
            ),
        ),
    ),
    (
        150.0,
        (
            Recommendation(
                category="Transport",
                title="Move two car days a week to public transport or a shared ride",
                detail=(
                    "Pick the two days with the most predictable commute and use "
                    "a bus, metro, or a carpool with a colleague. Two days a week "
                    "removes around 40% of a typical commuting footprint."
                ),
                cost=COST_LOW,
                est_saving="roughly 30-40% of commuting emissions",
            ),
            Recommendation(
                category="Transport",
                title="Keep the car maintained, plan the next one smaller",
                detail=(
                    "A dirty air filter, worn spark plugs and under-inflated tyres "
                    "quietly add fuel. When the car is eventually replaced, a "
                    "smaller or hybrid model is the single biggest lever you have."
                ),
                cost=COST_INVEST,
                est_saving="5-10% now, much more at replacement time",
            ),
        ),
    ),
)

WASTE_TIERS: tuple[tuple[float, tuple[Recommendation, ...]], ...] = (
    (
        0.0,
        (
            Recommendation(
                category="Waste",
                title="Start one clean separation bin",
                detail=(
                    "Keep paper and cardboard apart from food waste. Clean, dry, "
                    "separated material is what recyclers can actually accept; "
                    "mixed wet waste is not."
                ),
                cost=COST_NONE,
                est_saving="diverts 20-30% of household waste",
            ),
        ),
    ),
    (
        15.0,
        (
            Recommendation(
                category="Waste",
                title="Plan meals to cut thrown-away food",
                detail=(
                    "Food waste in landfill produces methane, the strongest part "
                    "of a waste footprint. A weekly meal plan and a 'eat first' "
                    "shelf in the fridge typically cut spoilage by a third."
                ),
                cost=COST_NONE,
                est_saving="0.5-1 kg CO2e per kg of food saved",
            ),
            Recommendation(
                category="Waste",
                title="Repair, refill, buy second-hand first",
                detail=(
                    "Before replacing a small appliance, phone or piece of "
                    "furniture, try a repair shop or a second-hand listing. "
                    "Reuse avoids both the waste and the manufacturing emissions."
                ),
                cost=COST_LOW,
                est_saving="avoids several kg CO2e per item",
            ),
        ),
    ),
    (
        45.0,
        (
            Recommendation(
                category="Waste",
                title="Compost food scraps",
                detail=(
                    "A lidded bucket or a small balcony composter turns vegetable "
                    "scraps into soil and keeps them out of landfill, where they "
                    "would generate methane. Add dry leaves or cardboard to keep "
                    "it odour-free."
                ),
                cost=COST_LOW,
                est_saving="roughly 0.3-0.5 kg CO2e per kg of scraps",
            ),
            Recommendation(
                category="Waste",
                title="Find your nearest recycler for the awkward items",
                detail=(
                    "Batteries, electronics, cooking oil and medicine blister "
                    "packs do not belong in household waste. Collect them in one "
                    "box and drop them at a supermarket or municipal collection "
                    "point a few times a year."
                ),
                cost=COST_NONE,
                est_saving="keeps hazardous waste out of landfill",
            ),
        ),
    ),
)

#: Extra tips used when the question itself names a topic.
TOPIC_TIPS: dict[str, tuple[str, tuple[Recommendation, ...]]] = {
    "water": (
        "water",
        (
            Recommendation(
                category="Water",
                title="Fix drips and fit aerators",
                detail=(
                    "A dripping tap can waste tens of litres a day. A tap aerator "
                    "costs very little and cuts flow by half without changing how "
                    "the tap feels. Water also carries a hidden energy cost: "
                    "pumping and heating it."
                ),
                cost=COST_LOW,
                est_saving="20-50% of tap water use",
            ),
            Recommendation(
                category="Water",
                title="Shorten showers and reuse grey water",
                detail=(
                    "A four-minute shower uses a fraction of a bath. Water from "
                    "rinsing vegetables or the last rinse of laundry can go on "
                    "plants or the balcony floor instead of down the drain."
                ),
                cost=COST_NONE,
                est_saving="tens of litres per day",
            ),
        ),
    ),
    "food": (
        "food",
        (
            Recommendation(
                category="Food",
                title="Shift two meals a week towards plants",
                detail=(
                    "Beef and lamb carry the largest footprint per kilo; lentils, "
                    "beans, eggs and chicken are far lighter. Two plant-based "
                    "dinners a week is a realistic start that costs less, not more."
                ),
                cost=COST_NONE,
                est_saving="roughly 20-40 kg CO2e per month",
            ),
            Recommendation(
                category="Food",
                title="Buy seasonal and local where it is cheaper",
                detail=(
                    "Seasonal produce usually needs less heating, cold storage and "
                    "transport. A weekly market trip often costs less than "
                    "out-of-season supermarket imports."
                ),
                cost=COST_NONE,
                est_saving="small per item, meaningful over a month",
            ),
        ),
    ),
    "waste": (
        "waste",
        (
            Recommendation(
                category="Waste",
                title="Check what your local collector actually accepts",
                detail=(
                    "Recycling rules differ by city. Rinse containers, keep paper "
                    "dry, and leave out plastic films unless your collector takes "
                    "them; one contaminated bag can send a whole load to landfill."
                ),
                cost=COST_NONE,
                est_saving="improves the recycling rate of what you already sort",
            ),
        ),
    ),
    "energy": (
        "electricity",
        (
            Recommendation(
                category="Electricity",
                title="Read your meter for one week",
                detail=(
                    "Note the reading at the same time each day for a week. The "
                    "pattern shows what your baseline load is before you change "
                    "anything, which makes any saving measurable."
                ),
                cost=COST_NONE,
                est_saving="gives you a baseline to measure against",
            ),
        ),
    ),
    "transport": (
        "transport",
        (
            Recommendation(
                category="Transport",
                title="Compare your usual route options once",
                detail=(
                    "Check the bus or metro time and cost for your regular trip. "
                    "People often assume it is far slower than it is; if it is "
                    "close, the saving is immediate."
                ),
                cost=COST_NONE,
                est_saving="depends on the trip replaced",
            ),
        ),
    ),
}

#: Regex fragments that route a question to a topic. Each fragment is anchored
#: on word boundaries when matched, so "car" does not fire on "carbon" and "eat"
#: does not fire on "heat". Longer, more specific matches win over generic ones.
TOPIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "water": (
        "water", "showers?", "taps?", "toilets?", "irrigation", "grey ?water",
        "leak(s|ing|y)?", "drip(s|ping)?", "flush(es|ing)?",
    ),
    "food": (
        "foods?", "diets?", "meals?", "meat", "vegetarian", "vegan", "protein",
        "eating", "groceries", "cooking",
    ),
    "waste": (
        "recycl(e|es|ed|ing)", "plastics?", "sorting", "compost(s|ing)?", "bins?",
        "landfill", "food waste", "trash", "rubbish", "garbage", "packaging",
    ),
    "energy": (
        "electric(ity|al)?", "energy", "kwh", "air ?condition(er|ers|ing)?",
        "appliances?", "solar", "lighting", "bulbs?", "heaters?", "water heater",
        "insulat(e|ion|ing)", "fridge", "refrigerator",
    ),
    "transport": (
        "cars?", "driv(e|es|ing)", "commut(e|es|ing)", "buses?", "bus", "metro",
        "trains?", "transport", "fuel", "petrol", "flights?", "cycling", "bikes?",
        "walking", "electric (car|vehicle)s?", "hybrid cars?",
    ),
}


class RecommendationGenerator:
    """Turns a footprint plus a question into an ordered action list."""

    def generate(
        self,
        footprint: FootprintBreakdown,
        question: str = "",
        limit: int = 4,
    ) -> list[Recommendation]:
        """Return at most ``limit`` recommendations, most relevant first."""
        if limit < 1:
            return []

        recommendations: list[Recommendation] = []
        seen: set[str] = set()

        # 1. One tip for the topic the user actually asked about, so the answer
        #    responds to the question rather than only to the numbers.
        topic_tips = list(self._topic_tips(question))
        if topic_tips:
            self._add(topic_tips.pop(0), recommendations, seen)

        # 2. Actions for the categories that actually contribute emissions,
        #    largest contributor first. This is where the real savings are.
        ranked_categories = sorted(
            ((name, kg) for name, kg in footprint.categories.items() if kg > 0),
            key=lambda item: item[1],
            reverse=True,
        )
        for name, kg in ranked_categories:
            if len(recommendations) >= limit:
                break
            tiers = self._tiers_for(name)
            if not tiers:
                continue
            actions = self._tier_actions(tiers, kg)
            for action in actions:
                self._add(action, recommendations, seen)
                if len(recommendations) >= limit:
                    break

        # 3. Any further tips for the question's topic.
        for tip in topic_tips:
            if len(recommendations) >= limit:
                break
            self._add(tip, recommendations, seen)

        # 4. Never return an empty list: with no activity entered, offer a
        #    starting point instead.
        if not recommendations:
            recommendations.extend(self._starter_actions())

        recommendations = recommendations[:limit]

        # 5. Budget guard: a heavy footprint unlocks deeper actions that cost
        #    money, so make sure at least one free action is always offered.
        if recommendations and not any(
            item.cost == COST_NONE for item in recommendations
        ):
            free_action = self._free_action_for(footprint, recommendations)
            if free_action is not None:
                recommendations = ([free_action] + recommendations)[:limit]

        return recommendations

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _tiers_for(category: str) -> tuple[tuple[float, tuple[Recommendation, ...]], ...]:
        return {
            "Electricity": ELECTRICITY_TIERS,
            "Transport": TRANSPORT_TIERS,
            "Waste": WASTE_TIERS,
        }.get(category, ())

    @staticmethod
    def _tier_actions(
        tiers: Sequence[tuple[float, tuple[Recommendation, ...]]], kg: float
    ) -> tuple[Recommendation, ...]:
        """Pick the highest tier whose threshold the category has passed."""
        chosen: tuple[Recommendation, ...] = ()
        for threshold, actions in tiers:
            if kg >= threshold:
                chosen = actions
        return chosen

    @staticmethod
    def _topic_tips(question: str) -> list[Recommendation]:
        """Return tips for the single topic the question is most clearly about.

        Each topic scores the total length of its matched keywords, so a specific
        phrase ("water heater", "electric car", "food waste") beats a generic
        word ("water", "electric", "food").
        """
        text = (question or "").lower()
        if not text.strip():
            return []

        best_topic: str | None = None
        best_score = 0
        for topic, patterns in TOPIC_PATTERNS.items():
            score = 0
            for pattern in patterns:
                match = re.search(rf"\b(?:{pattern})\b", text)
                if match:
                    score += len(match.group(0))
            if score > best_score:
                best_topic, best_score = topic, score

        if best_topic is None:
            return []
        return list(TOPIC_TIPS[best_topic][1])

    @staticmethod
    def _add(
        action: Recommendation,
        collected: list[Recommendation],
        seen: set[str],
    ) -> None:
        if action.title not in seen:
            seen.add(action.title)
            collected.append(action)

    def _free_action_for(
        self,
        footprint: FootprintBreakdown,
        already_chosen: Sequence[Recommendation],
    ) -> Recommendation | None:
        """Find a zero-cost action for the biggest category.

        Tier-0 actions are always free or nearly free, so they are the reliable
        source of a "do this today at no cost" suggestion.
        """
        chosen_titles = {item.title for item in already_chosen}
        ranked = sorted(
            ((name, kg) for name, kg in footprint.categories.items() if kg > 0),
            key=lambda item: item[1],
            reverse=True,
        )
        for name, _ in ranked:
            tiers = self._tiers_for(name)
            if not tiers:
                continue
            for action in tiers[0][1]:
                if action.cost == COST_NONE and action.title not in chosen_titles:
                    return action
        return None

    @staticmethod
    def _starter_actions() -> list[Recommendation]:
        return [
            Recommendation(
                category="Getting started",
                title="Enter your monthly numbers to get specific advice",
                detail=(
                    "Add electricity in kWh, car distance in km and household "
                    "waste in kg from a recent bill, then analyse again. Without "
                    "them the advice can only be general."
                ),
                cost=COST_NONE,
                est_saving="makes every later recommendation measurable",
            ),
            Recommendation(
                category="Getting started",
                title="Start with the biggest category, not the easiest one",
                detail=(
                    "Once you have numbers, EcoMind AI ranks your categories. "
                    "Changing the largest one first gives the biggest result for "
                    "the same effort."
                ),
                cost=COST_NONE,
                est_saving="maximises impact per hour spent",
            ),
        ]
