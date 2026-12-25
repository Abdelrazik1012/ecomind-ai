"""FastAPI backend for EcoMind AI.

Endpoints
---------
``GET  /``               small index describing the service
``GET  /health``         liveness plus mode, knowledge-base and storage stats
``POST /ask``            run the full agent workflow for one question
``GET  /reports``        most recent stored reports
``GET  /reports/{id}``   one stored report

The application object is built by :func:`create_app`, which takes an optional
:class:`Settings`; the tests use that to point at a temporary database and to
run without credentials.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .agent import MAX_QUESTION_LENGTH, EcoMindAgent
from .calculator import (
    MAX_CAR_KM,
    MAX_ELECTRICITY_KWH,
    MAX_WASTE_KG,
    REFERENCE_ANNUAL_KG_PER_PERSON,
)
from .config import Settings

logger = logging.getLogger("ecomind.api")

API_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    """Body of ``POST /ask``."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How can I cut my electricity use at home?",
                "electricity_kwh": 320,
                "car_km": 450,
                "waste_kg": 35,
            }
        }
    )

    question: str = Field(
        ...,
        min_length=3,
        max_length=MAX_QUESTION_LENGTH,
        description="The sustainability question, in natural language.",
    )
    electricity_kwh: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_ELECTRICITY_KWH,
        description="Monthly household electricity use in kWh.",
    )
    car_km: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_CAR_KM,
        description="Monthly distance driven in a private petrol car, in km.",
    )
    waste_kg: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_WASTE_KG,
        description="Monthly household waste sent to landfill, in kg.",
    )


class InputsModel(BaseModel):
    electricity_kwh: float
    car_km: float
    waste_kg: float


class FootprintModel(BaseModel):
    inputs: InputsModel
    electricity_kg: float = Field(description="kg CO2e per month from electricity.")
    transport_kg: float = Field(description="kg CO2e per month from car travel.")
    waste_co2e_kg: float = Field(description="kg CO2e per month from landfill waste.")
    total_kg: float = Field(description="Total kg CO2e per month.")
    annual_total_kg: float = Field(description="Monthly total projected over a year.")
    highest_category: str = Field(description="Largest contributing category.")
    shares: dict[str, float] = Field(description="Each category's share of the total.")


class SourceModel(BaseModel):
    document: str = Field(description="Knowledge-base file the chunk came from.")
    heading: str
    score: float = Field(description="Cosine similarity between question and chunk.")
    excerpt: str


class RecommendationModel(BaseModel):
    category: str
    title: str
    detail: str
    cost: str
    est_saving: str


class TraceStepModel(BaseModel):
    step: str
    status: str
    detail: str


class AskResponse(BaseModel):
    report_id: str
    created_at: str
    question: str
    answer: str = Field(description="Generated answer, grounded in the sources below.")
    mode: str = Field(description="'llm', 'demo' (no key) or 'fallback' (LLM failed).")
    model: str | None = Field(default=None, description="Model used, when applicable.")
    sources: list[SourceModel]
    footprint: FootprintModel
    recommendations: list[RecommendationModel]
    trace: list[TraceStepModel] = Field(description="Agent workflow steps, in order.")
    latency_ms: float


class ReportSummary(BaseModel):
    id: str
    created_at: str
    question: str
    mode: str
    model: str | None = None
    total_kg: float
    highest_category: str | None = None


class ReportsResponse(BaseModel):
    count: int
    reports: list[ReportSummary]


class HealthResponse(BaseModel):
    status: str
    mode: str
    llm_model: str | None
    knowledge_base: dict[str, Any]
    reports_stored: int
    database: str
    version: str = API_VERSION
    reference_annual_kg_per_person: float = REFERENCE_ANNUAL_KG_PER_PERSON


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application around one :class:`EcoMindAgent`."""
    resolved = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Building the agent loads the knowledge base, fits the TF-IDF index and
        # creates the SQLite schema, so a broken install fails at startup rather
        # than on the first request.
        agent = EcoMindAgent(resolved)
        application.state.agent = agent
        logger.info(
            "EcoMind AI ready in %s mode (%d documents, %d chunks)",
            agent.mode,
            len(agent.knowledge_base.documents),
            agent.knowledge_base.chunk_count,
        )
        yield

    application = FastAPI(
        title="EcoMind AI",
        description=(
            "Intelligent sustainability assistant combining TF-IDF retrieval, "
            "deterministic carbon accounting and an optional OpenAI-compatible "
            "language model."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

    def get_agent(request: Request) -> EcoMindAgent:
        agent = getattr(request.app.state, "agent", None)
        if agent is None:  # pragma: no cover - only if lifespan was bypassed
            raise HTTPException(status_code=503, detail="The agent is not ready yet.")
        return agent

    @application.get("/", tags=["meta"])
    def index() -> dict[str, Any]:
        """Discoverability helper for anyone opening the API root in a browser."""
        return {
            "name": "EcoMind AI",
            "version": API_VERSION,
            "docs": "/docs",
            "endpoints": ["/health", "/ask", "/reports"],
        }

    @application.get("/health", response_model=HealthResponse, tags=["meta"])
    def health(request: Request) -> dict[str, Any]:
        """Liveness check plus the runtime facts a demo needs."""
        payload = get_agent(request).health()
        payload["version"] = API_VERSION
        payload["reference_annual_kg_per_person"] = REFERENCE_ANNUAL_KG_PER_PERSON
        return payload

    @application.post("/ask", response_model=AskResponse, tags=["assistant"])
    def ask(payload: AskRequest, request: Request) -> dict[str, Any]:
        """Answer a sustainability question and store the report.

        Validation errors (negative activity, too-short question) are rejected by
        Pydantic with HTTP 422 before any work happens.
        """
        agent = get_agent(request)
        try:
            result = agent.analyze(
                question=payload.question,
                electricity_kwh=payload.electricity_kwh,
                car_km=payload.car_km,
                waste_kg=payload.waste_kg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result.to_dict()

    @application.get("/reports", response_model=ReportsResponse, tags=["reports"])
    def list_reports(
        request: Request,
        limit: int = Query(default=10, ge=1, le=100, description="How many reports."),
    ) -> dict[str, Any]:
        """Newest reports first."""
        records = get_agent(request).history(limit)
        return {
            "count": len(records),
            "reports": [
                {
                    "id": record.id,
                    "created_at": record.created_at,
                    "question": record.question,
                    "mode": record.mode,
                    "model": record.model,
                    "total_kg": record.total_kg,
                    "highest_category": record.highest_category,
                }
                for record in records
            ],
        }

    @application.get("/reports/{report_id}", tags=["reports"])
    def get_report(report_id: str, request: Request) -> dict[str, Any]:
        """Full detail of one stored report, including its answer and sources."""
        record = get_agent(request).database.get_report(report_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Report not found.")
        return record.to_dict()

    @application.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        # Log the detail, return a safe message: no stack traces over HTTP.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check the server logs."},
        )

    return application


#: ASGI entry point used by ``uvicorn app.api:app``.
app = create_app()
