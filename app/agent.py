"""The agent workflow that ties retrieval, calculation, generation and storage.

``EcoMindAgent.analyze`` is the single entry point used by both the API and the
UI. It runs the same six steps every time, records what it did in a trace (which
is handy when demonstrating the project), and always returns an answer:

1. Understand the question (normalise and validate it).
2. Retrieve relevant knowledge chunks with TF-IDF.
3. Calculate the carbon footprint deterministically, if activity was given.
4. Generate rule-based recommendations for the largest category.
5. Produce an answer: the LLM when credentials exist, otherwise a transparent
   Demo Mode answer assembled from steps 2-4.
6. Persist the interaction in SQLite and return the report id.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .calculator import FootprintBreakdown, calculate_footprint
from .config import Settings
from .database import ReportDatabase, ReportRecord, new_report_id, utc_now_iso
from .llm import LLMError, LLMService
from .rag import KnowledgeBase, RetrievedChunk
from .recommendations import Recommendation, RecommendationGenerator

#: Modes reported to the user. ``fallback`` means an API key was configured but
#: the call failed, so the grounded fallback answer was used instead.
MODE_LLM = "llm"
MODE_DEMO = "demo"
MODE_FALLBACK = "fallback"

MAX_QUESTION_LENGTH = 1000


@dataclass
class AgentResult:
    """Everything one analysis produced."""

    answer: str
    mode: str
    question: str
    footprint: FootprintBreakdown
    sources: list[RetrievedChunk] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    report_id: str = ""
    created_at: str = ""
    model: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready payload for the API."""
        return {
            "report_id": self.report_id,
            "created_at": self.created_at,
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "model": self.model,
            "sources": [source.to_dict() for source in self.sources],
            "footprint": self.footprint.to_dict(),
            "recommendations": [item.to_dict() for item in self.recommendations],
            "trace": self.trace,
            "latency_ms": self.latency_ms,
        }


class EcoMindAgent:
    """Orchestrates the sustainability assistant."""

    def __init__(
        self,
        settings: Settings | None = None,
        knowledge_base: KnowledgeBase | None = None,
        database: ReportDatabase | None = None,
        llm: LLMService | None = None,
        recommender: RecommendationGenerator | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.knowledge_base = knowledge_base or KnowledgeBase.from_directory(
            self.settings.knowledge_dir,
            self.settings.chunk_size_words,
            self.settings.chunk_overlap_words,
        )
        self.database = database or ReportDatabase(self.settings.database_path)
        self.database.initialize()
        self.llm = llm or LLMService(self.settings)
        self.recommender = recommender or RecommendationGenerator()

    # -- public API ---------------------------------------------------------
    @property
    def mode(self) -> str:
        """The mode a *new* request would use (``llm`` or ``demo``)."""
        return MODE_LLM if self.llm.available else MODE_DEMO

    def analyze(
        self,
        question: str,
        electricity_kwh: float = 0.0,
        car_km: float = 0.0,
        waste_kg: float = 0.0,
    ) -> AgentResult:
        """Run the full workflow and store the report.

        Raises:
            ValueError: if the question is empty/too long or an activity value is
                negative. The API maps this to HTTP 422 before it gets here.
        """
        started = time.perf_counter()
        trace: list[dict[str, Any]] = []

        # --- Step 1: understand the question ------------------------------
        cleaned = self._normalise_question(question)
        trace.append(
            {"step": "understand_question", "status": "ok", "detail": cleaned[:120]}
        )

        # --- Step 2: retrieve knowledge -----------------------------------
        chunks = self.knowledge_base.search(cleaned, top_k=self.settings.top_k)
        trace.append(
            {
                "step": "retrieve_knowledge",
                "status": "ok" if chunks else "empty",
                "detail": f"{len(chunks)} chunk(s) from "
                + (", ".join(sorted({c.document for c in chunks})) or "no document"),
            }
        )

        # --- Step 3: calculate the footprint ------------------------------
        footprint = calculate_footprint(electricity_kwh, car_km, waste_kg)
        trace.append(
            {
                "step": "calculate_footprint",
                "status": "ok",
                "detail": f"{footprint.total_kg:.2f} kg CO2e per month, "
                f"largest: {footprint.highest_category}",
            }
        )

        # --- Step 4: recommendations --------------------------------------
        recommendations = self.recommender.generate(footprint, cleaned)
        trace.append(
            {
                "step": "generate_recommendations",
                "status": "ok",
                "detail": f"{len(recommendations)} action(s)",
            }
        )

        # --- Step 5: generate the answer ----------------------------------
        mode, model, answer, generation_note = self._generate_answer(
            cleaned, chunks, footprint, recommendations
        )
        trace.append(
            {"step": "generate_answer", "status": mode, "detail": generation_note}
        )

        # --- Step 6: persist ----------------------------------------------
        report = ReportRecord(
            id=new_report_id(),
            created_at=utc_now_iso(),
            question=cleaned,
            answer=answer,
            mode=mode,
            model=model,
            electricity_kwh=round(footprint.electricity_kwh, 3),
            car_km=round(footprint.car_km, 3),
            waste_kg=round(footprint.waste_kg, 3),
            electricity_kg=round(footprint.electricity_kg, 3),
            transport_kg=round(footprint.transport_kg, 3),
            waste_co2e_kg=round(footprint.waste_co2e_kg, 3),
            total_kg=footprint.total_kg,
            highest_category=footprint.highest_category,
            sources=[chunk.to_dict() for chunk in chunks],
        )
        self.database.save_report(report)
        trace.append(
            {"step": "save_report", "status": "ok", "detail": f"report {report.id}"}
        )

        return AgentResult(
            answer=answer,
            mode=mode,
            question=cleaned,
            footprint=footprint,
            sources=chunks,
            recommendations=recommendations,
            report_id=report.id,
            created_at=report.created_at,
            model=model,
            trace=trace,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def history(self, limit: int = 10) -> list[ReportRecord]:
        """Recent reports, newest first."""
        return self.database.list_reports(limit)

    def health(self) -> dict[str, Any]:
        """Small status payload used by ``GET /health`` and the UI sidebar."""
        return {
            "status": "ok",
            "mode": self.mode,
            "llm_model": self.llm.model_name if self.llm.available else None,
            "knowledge_base": self.knowledge_base.summary(),
            "reports_stored": self.database.count_reports(),
            "database": str(self.database.path),
        }

    # -- generation ---------------------------------------------------------
    def _generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        footprint: FootprintBreakdown,
        recommendations: list[Recommendation],
    ) -> tuple[str, str | None, str, str]:
        """Return ``(mode, model, answer, note)``.

        The LLM is only called when credentials exist. Any failure degrades to
        the transparent fallback answer instead of an exception, so a demo never
        dies because of a network problem.
        """
        if self.llm.available:
            try:
                response = self.llm.generate(question, chunks, footprint)
                note = (
                    f"{response.model} answered in {response.latency_ms:.0f} ms "
                    f"({response.prompt_tokens or 0} prompt tokens, "
                    f"{response.completion_tokens or 0} completion tokens)"
                )
                return MODE_LLM, response.model, response.text, note
            except LLMError as exc:
                note = f"LLM call failed ({exc}); served the grounded fallback"
                answer = self._build_demo_answer(
                    question,
                    chunks,
                    footprint,
                    recommendations,
                    header=(
                        "> **Language model unavailable.** The call failed "
                        f"({_escape_quote(str(exc))}). The answer below is the "
                        "grounded fallback: retrieved knowledge plus the "
                        "calculator's results, not an LLM response."
                    ),
                )
                return MODE_FALLBACK, None, answer, note

        answer = self._build_demo_answer(
            question, chunks, footprint, recommendations
        )
        return MODE_DEMO, None, answer, "demo answer built without an LLM"

    def _build_demo_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        footprint: FootprintBreakdown,
        recommendations: list[Recommendation],
        header: str | None = None,
    ) -> str:
        """Compose an honest, useful answer without any model call."""
        notice = header or (
            "> **Demo Mode.** No LLM credentials are configured, so this answer "
            "was assembled from the retrieved knowledge base and the "
            "deterministic calculator. It was not generated by a language model. "
            "Set `OPENAI_API_KEY` to enable real generation."
        )

        lines: list[str] = [notice, ""]

        # Footprint summary
        if footprint.is_zero_activity:
            lines.append(
                "**No activity was entered**, so no footprint could be estimated. "
                "Fill in electricity (kWh), car distance (km) and waste (kg) for "
                "a monthly estimate."
            )
        else:
            lines.append(
                f"**Estimated footprint: {_fmt(footprint.total_kg)} kg CO2e per "
                f"month** (about {_fmt(footprint.annual_total_kg)} kg per year)."
            )
            lines.append("")
            shares = footprint.shares
            lines.append(
                f"- Electricity: {_fmt(footprint.electricity_kg)} kg CO2e "
                f"({shares['Electricity'] * 100:.1f}%) from "
                f"{_fmt(footprint.electricity_kwh)} kWh"
            )
            lines.append(
                f"- Transport: {_fmt(footprint.transport_kg)} kg CO2e "
                f"({shares['Transport'] * 100:.1f}%) from "
                f"{_fmt(footprint.car_km)} km by car"
            )
            lines.append(
                f"- Waste: {_fmt(footprint.waste_co2e_kg)} kg CO2e "
                f"({shares['Waste'] * 100:.1f}%) from "
                f"{_fmt(footprint.waste_kg)} kg of waste"
            )
            lines.append("")
            lines.append(
                f"The largest category is **{footprint.highest_category}**, which "
                "is where a change costs you the least effort for the most result."
            )
            comparison = footprint.comparison_to_reference
            if comparison is not None:
                lines.append(
                    f"For scale, that annual figure is about {comparison:.1f}x an "
                    "illustrative global average of 4.7 tonnes CO2e per person per "
                    "year. It is a comparison only: the factors are averages, so "
                    "treat every number here as an estimate."
                )
        lines.append("")

        # Retrieved knowledge
        if chunks:
            lines.append("**What the knowledge base says** (most relevant excerpts):")
            lines.append("")
            for index, chunk in enumerate(chunks[:3], start=1):
                lines.append(
                    f"{index}. **{chunk.document}** - *{chunk.chunk.heading}* "
                    f"(relevance {chunk.score:.2f}): {_trim_excerpt(chunk.chunk.text)}"
                )
        else:
            lines.append(
                "**The knowledge base did not contain a strong match** for this "
                "question. Try naming the topic directly, for example "
                '"how can I cut electricity use at home?" or "what goes in the '
                'recycling bin?".'
            )
        lines.append("")

        # Recommendations
        if recommendations:
            lines.append("**Practical next steps:**")
            lines.append("")
            for index, item in enumerate(recommendations, start=1):
                lines.append(
                    f"{index}. **{item.title}** ({item.cost}): {item.detail} "
                    f"*Rough saving: {item.est_saving}.*"
                )
            lines.append("")

        lines.append(
            "_Every footprint number comes from documented emission factors and "
            "is an estimate, not a measurement._"
        )
        return "\n".join(lines).strip()

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _normalise_question(question: str) -> str:
        if not isinstance(question, str):
            raise ValueError("question must be a string")
        cleaned = " ".join(question.split())
        if not cleaned:
            raise ValueError("question must not be empty")
        if len(cleaned) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"question is too long ({len(cleaned)} characters); "
                f"keep it under {MAX_QUESTION_LENGTH}"
            )
        return cleaned

def _fmt(value: float) -> str:
    """Format a number with thousands separators and no pointless decimals."""
    if abs(value - round(value)) < 0.05:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def _trim_excerpt(text: str, limit: int = 380) -> str:
    """Shorten an excerpt at a sentence boundary so it reads naturally."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit]
    for separator in (". ", "; ", ", "):
        position = cut.rfind(separator)
        if position > limit * 0.5:
            return cut[: position + 1].strip()
    return cut.rstrip() + "..."


def _escape_quote(text: str, limit: int = 160) -> str:
    """Make a one-line, markdown-safe version of an error message."""
    flat = " ".join(text.split())
    return flat[:limit].replace("*", "").replace("_", " ")
