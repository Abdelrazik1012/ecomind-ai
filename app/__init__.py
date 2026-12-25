"""EcoMind AI — Intelligent Sustainability Assistant.

A small, complete Generative AI application:

* :mod:`app.rag` — TF-IDF retrieval over local Markdown knowledge
* :mod:`app.llm` — OpenAI-compatible chat-completions client
* :mod:`app.calculator` — deterministic carbon-footprint maths
* :mod:`app.recommendations` — rule-based, budget-aware advice
* :mod:`app.agent` — the six-step agent workflow
* :mod:`app.database` — SQLite persistence
* :mod:`app.api` — FastAPI backend
* :mod:`app.ui` — Streamlit dashboard
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
