"""Streamlit dashboard for EcoMind AI.

Run with::

    streamlit run app/ui.py

The page is a single form: a question, three monthly activity inputs and an
Analyze button. Results are shown as footprint metrics, the answer, the
recommendations, the retrieved sources and the recent report history.

Everything the UI shows comes from :class:`app.agent.EcoMindAgent`, so the same
logic is exercised by the API and by the tests.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import datetime
from pathlib import Path

# Streamlit executes this file directly and puts ``app/`` on sys.path, so the
# project root has to be added explicitly for ``import app.*`` to resolve.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.agent import AgentResult, EcoMindAgent
from app.calculator import MAX_CAR_KM, MAX_ELECTRICITY_KWH, MAX_WASTE_KG
from app.config import Settings

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EcoMind AI — Intelligent Sustainability Assistant",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Typography and spacing */
    html, body, [class*="css"] {
        font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }

    /* Brand header */
    .eco-hero {
        background: linear-gradient(120deg, #0f5132 0%, #1a7f4b 55%, #4caf7d 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 26px 30px 22px 30px;
        margin-bottom: 18px;
        box-shadow: 0 10px 26px rgba(15, 81, 50, 0.18);
    }
    .eco-hero h1 { margin: 0; font-size: 2.05rem; letter-spacing: -0.5px; }
    .eco-hero p { margin: 8px 0 0 0; font-size: 1.02rem; opacity: 0.92; max-width: 760px; }
    .eco-hero .eco-tag {
        display: inline-block; margin-top: 14px; padding: 4px 12px;
        background: rgba(255,255,255,0.16); border-radius: 999px;
        font-size: 0.78rem; letter-spacing: 0.4px; text-transform: uppercase;
    }

    /* Section headings */
    .eco-section {
        font-size: 1.12rem; font-weight: 650; color: #143d2b;
        margin: 22px 0 8px 0; padding-bottom: 6px;
        border-bottom: 2px solid #e4efe8;
    }

    /* Recommendation cards */
    .eco-card {
        background: #f7fbf8; border: 1px solid #dcece2; border-left: 5px solid #1a7f4b;
        border-radius: 12px; padding: 14px 16px; margin-bottom: 10px;
    }
    .eco-card h4 { margin: 0 0 6px 0; font-size: 1rem; color: #143d2b; }
    .eco-card p { margin: 0; font-size: 0.92rem; color: #33463c; line-height: 1.5; }
    .eco-badges { margin-top: 9px; }
    .eco-badge {
        display: inline-block; font-size: 0.72rem; padding: 2px 9px; margin-right: 6px;
        border-radius: 999px; background: #e4efe8; color: #143d2b; font-weight: 600;
    }

    /* Source rows */
    .eco-source {
        font-size: 0.88rem; color: #33463c; padding: 7px 10px;
        border-radius: 8px; background: #f4f7f5; margin-bottom: 6px;
    }

    /* Answer panel */
    .eco-answer {
        background: #ffffff; border: 1px solid #e2ebe5; border-radius: 12px;
        padding: 6px 18px; box-shadow: 0 3px 10px rgba(20, 61, 43, 0.05);
    }
    footer { visibility: hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the knowledge base…")
def load_agent(knowledge_dir: str, database_path: str) -> EcoMindAgent:
    """Build one agent per (knowledge dir, database) pair and reuse it."""
    base = Settings.from_env()
    settings = dataclasses.replace(
        base,
        knowledge_dir=Path(knowledge_dir),
        database_path=Path(database_path),
    )
    return EcoMindAgent(settings)


def format_local_timestamp(value: str) -> str:
    """Render a stored UTC timestamp in the viewer's local time."""
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d %b %Y, %H:%M")
    except (ValueError, TypeError):
        return value


def render_recommendations(result: AgentResult) -> None:
    if not result.recommendations:
        st.caption("No recommendations for this input yet.")
        return
    for item in result.recommendations:
        st.markdown(
            f"""
            <div class="eco-card">
                <h4>{item.title}</h4>
                <p>{item.detail}</p>
                <div class="eco-badges">
                    <span class="eco-badge">{item.category}</span>
                    <span class="eco-badge">{item.cost}</span>
                    <span class="eco-badge">Saving: {item.est_saving}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sources(result: AgentResult) -> None:
    if not result.sources:
        st.info(
            "No knowledge-base chunk passed the relevance threshold for this "
            "question. Try naming the topic, for example 'water', 'recycling' or "
            "'public transport'."
        )
        return
    for index, source in enumerate(result.sources, start=1):
        with st.expander(
            f"{index}. {source.document} · {source.chunk.heading} · "
            f"score {source.score:.2f}"
        ):
            st.write(source.chunk.text)
            st.caption(
                f"Chunk {source.chunk.chunk_id} · {source.chunk.word_count} words · "
                f"cosine similarity {source.score:.3f}"
            )


def render_footprint(result: AgentResult) -> None:
    footprint = result.footprint
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monthly footprint", f"{footprint.total_kg:,.1f} kg CO2e")
    col2.metric("Electricity", f"{footprint.electricity_kg:,.1f} kg")
    col3.metric("Transport", f"{footprint.transport_kg:,.1f} kg")
    col4.metric("Waste", f"{footprint.waste_co2e_kg:,.1f} kg")

    if footprint.is_zero_activity:
        st.caption(
            "No activity entered yet. Add your monthly numbers to see a footprint."
        )
        return

    chart_data = pd.DataFrame(
        {"kg CO2e per month": dict(footprint.categories)}
    )
    left, right = st.columns([3, 2])
    with left:
        st.bar_chart(chart_data, height=230)
    with right:
        st.markdown(
            f"**Largest category:** {footprint.highest_category}  \n"
            f"**Annual estimate:** {footprint.annual_total_kg:,.0f} kg CO2e  \n"
            f"**Electricity:** {footprint.electricity_kwh:,.0f} kWh · "
            f"**Car:** {footprint.car_km:,.0f} km · "
            f"**Waste:** {footprint.waste_kg:,.0f} kg"
        )
        comparison = footprint.comparison_to_reference
        if comparison is not None:
            st.caption(
                f"About {comparison:.1f}x an illustrative global average of "
                "4.7 t CO2e per person per year. All figures are estimates."
            )


def render_history(agent: EcoMindAgent) -> None:
    records = agent.history(10)
    if not records:
        st.caption("No reports yet. Your first analysis will appear here.")
        return

    frame = pd.DataFrame(
        [
            {
                "When": format_local_timestamp(record.created_at),
                "Question": (
                    record.question
                    if len(record.question) <= 70
                    else record.question[:67] + "..."
                ),
                "Total kg CO2e": round(record.total_kg, 1),
                "Largest category": record.highest_category,
                "Mode": record.mode,
            }
            for record in records
        ]
    )
    st.dataframe(frame, hide_index=True, width="stretch")

    with st.expander("Open a stored report"):
        options = {
            f"{format_local_timestamp(r.created_at)} — {r.question[:60]}": r
            for r in records
        }
        label = st.selectbox("Report", list(options.keys()))
        chosen = options[label]
        st.markdown(chosen.answer)
        st.caption(
            f"Report id {chosen.id} · mode {chosen.mode} · "
            f"{chosen.total_kg:,.1f} kg CO2e per month"
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(agent: EcoMindAgent) -> None:
    with st.sidebar:
        st.markdown("### 🌱 EcoMind AI")
        st.caption("Intelligent Sustainability Assistant")

        health = agent.health()
        if health["mode"] == "llm":
            st.success(f"LLM connected · `{health['llm_model']}`")
        else:
            st.warning("Demo Mode — no LLM credentials")
            st.caption(
                "Retrieval and carbon calculations work fully. Answers are "
                "assembled from the knowledge base instead of generated."
            )

        st.divider()
        st.markdown("**Knowledge base**")
        knowledge = health["knowledge_base"]
        st.write(f"{knowledge['documents']} documents · {knowledge['chunks']} chunks")
        for name in knowledge["document_names"]:
            st.caption(f"· {name}")

        st.divider()
        st.markdown("**Storage**")
        st.write(f"{health['reports_stored']} stored report(s)")
        st.caption(str(health["database"]))

        st.divider()
        st.markdown("**How it works**")
        st.caption(
            "1. Your question is matched against the knowledge base with TF-IDF "
            "cosine similarity.\n"
            "2. The carbon calculator computes your footprint in plain Python.\n"
            "3. Recommendations are chosen from the largest category.\n"
            "4. A language model writes the answer from those inputs, when a key "
            "is configured.\n"
            "5. The interaction is saved to SQLite."
        )

        if health["reports_stored"]:
            if st.button("Clear report history", width="stretch"):
                agent.database.clear()
                st.cache_resource.clear()
                st.rerun()

        st.divider()
        st.caption(
            "Emission factors are illustrative averages. Results are estimates, "
            "not measurements."
        )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
def main() -> None:
    base_settings = Settings.from_env()

    st.markdown(
        """
        <div class="eco-hero">
            <h1>🌱 EcoMind AI</h1>
            <p>Understand your environmental impact and get practical,
            budget-aware steps to reduce it. Ask a question, add your monthly
            activity, and see where your emissions actually come from.</p>
            <span class="eco-tag">RAG · AI Agent · Carbon Accounting</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        agent = load_agent(
            str(base_settings.knowledge_dir), str(base_settings.database_path)
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"The knowledge base could not be loaded: {exc}")
        st.stop()

    render_sidebar(agent)

    if agent.mode == "demo":
        st.info(
            "**Demo Mode.** No `OPENAI_API_KEY` is configured, so answers are "
            "assembled from retrieved knowledge and the calculator — never "
            "presented as model output. Retrieval, calculations and reports all "
            "work normally."
        )

    st.markdown('<div class="eco-section">Ask about your impact</div>', unsafe_allow_html=True)

    with st.form("analysis_form", clear_on_submit=False):
        question = st.text_area(
            "Your sustainability question",
            value=(
                "How can I reduce my electricity use at home without spending "
                "much money?"
            ),
            height=90,
            help=(
                "Ask about energy, transport, waste, water or food. The answer is "
                "grounded in the local knowledge base."
            ),
        )

        col1, col2, col3 = st.columns(3)
        electricity = col1.number_input(
            "Monthly electricity (kWh)",
            min_value=0.0,
            max_value=float(MAX_ELECTRICITY_KWH),
            value=300.0,
            step=10.0,
            format="%.1f",
            help="From your electricity bill: total kWh used in a month.",
        )
        car_km = col2.number_input(
            "Monthly car distance (km)",
            min_value=0.0,
            max_value=float(MAX_CAR_KM),
            value=450.0,
            step=25.0,
            format="%.1f",
            help="Kilometres driven in a private petrol car in a month.",
        )
        waste = col3.number_input(
            "Monthly household waste (kg)",
            min_value=0.0,
            max_value=float(MAX_WASTE_KG),
            value=30.0,
            step=5.0,
            format="%.1f",
            help="Rough weight of the rubbish your household throws away in a month.",
        )

        submitted = st.form_submit_button(
            "Analyze my impact", type="primary", width="stretch"
        )

    if submitted:
        if not question.strip():
            st.warning("Please write a question first.")
        else:
            with st.spinner("Retrieving knowledge and calculating your footprint…"):
                try:
                    result = agent.analyze(
                        question=question,
                        electricity_kwh=electricity,
                        car_km=car_km,
                        waste_kg=waste,
                    )
                except ValueError as exc:
                    st.error(f"That input could not be used: {exc}")
                except Exception as exc:  # keep the dashboard alive
                    st.error(f"Something went wrong while analysing: {exc}")
                else:
                    st.session_state["result"] = result
                    st.session_state["result_at"] = format_local_timestamp(
                        result.created_at
                    )

    result: AgentResult | None = st.session_state.get("result")

    if result is None:
        st.markdown(
            '<div class="eco-section">Your report</div>', unsafe_allow_html=True
        )
        st.caption(
            "Press **Analyze my impact** to see your footprint, the answer, the "
            "retrieved sources and recommendations. Your question and numbers "
            "stay editable above."
        )
        st.markdown(
            '<div class="eco-section">Recent reports</div>', unsafe_allow_html=True
        )
        render_history(agent)
        return

    st.markdown('<div class="eco-section">Your report</div>', unsafe_allow_html=True)
    render_footprint(result)

    left, right = st.columns([3, 2], gap="large")

    with left:
        mode_label = {
            "llm": f"Generated by `{result.model}`",
            "demo": "Demo Mode answer (no LLM used)",
            "fallback": "LLM unavailable — grounded fallback answer",
        }.get(result.mode, result.mode)
        st.markdown(
            f'<div class="eco-section">Answer</div>', unsafe_allow_html=True
        )
        st.caption(
            f"{mode_label} · {st.session_state.get('result_at', '')} · "
            f"report `{result.report_id[:8]}` · {result.latency_ms:.0f} ms"
        )
        with st.container(border=True):
            st.markdown(result.answer)

        st.markdown(
            '<div class="eco-section">Recommended actions</div>',
            unsafe_allow_html=True,
        )
        render_recommendations(result)

    with right:
        st.markdown(
            '<div class="eco-section">Retrieved knowledge</div>',
            unsafe_allow_html=True,
        )
        render_sources(result)

        st.markdown(
            '<div class="eco-section">Agent workflow</div>', unsafe_allow_html=True
        )
        for step in result.trace:
            st.markdown(
                f'<div class="eco-source"><strong>{step["step"]}</strong> · '
                f'{step["status"]}<br>{step["detail"]}</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="eco-section">Recent reports</div>', unsafe_allow_html=True)
    render_history(agent)

    st.caption(
        "EcoMind AI is an academic project. Emission factors are illustrative "
        "averages, so every footprint figure is an estimate rather than a "
        "measurement."
    )


if __name__ == "__main__":
    main()
