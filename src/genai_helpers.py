from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Any, Dict
from pathlib import Path

from dotenv import load_dotenv

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DEFAULT_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
DEFAULT_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "1200"))


@dataclass
class GenAIResult:
    text: str
    model: str
    temperature: float
    max_tokens: int


def _require_openai() -> None:
    if OpenAI is None:
        raise RuntimeError("OpenAI SDK is not available. Install with: pip install openai")


def get_api_key() -> str:
    """Load .env and return OPENAI_API_KEY."""
    load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not found. Add it to your .env file (do NOT commit .env).")
    return key


def get_client() -> "OpenAI":
    _require_openai()
    return OpenAI(api_key=get_api_key())


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> GenAIResult:
    """Single-response helper using Chat Completions."""
    client = get_client()
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    return GenAIResult(text=text, model=model, temperature=temperature, max_tokens=max_tokens)


SYSTEM_ANALYST = """
You are a careful data scientist and technical writer.
You must only use the information provided by the user prompt.
If a detail is missing, say it is unknown.
Avoid causal claims unless supported by data.
Be concise, neutral, and accurate.
Do not invent prevalence rates (e.g., “majority”, “~25%”, “mostly 1”) unless exact counts are provided.
"""

def build_eda_summary_prompt(
    schema_text: str,
    numeric_stats_text: str,
    target_counts_text: str,
    cat_counts_text: str,
) -> str:
    return f"""
You are documenting a tabular dataset for a supervised learning project.

TASK:
1) Write a concise EDA summary:
   - 3–6 short paragraphs.
   - Mention the target distribution.
   - Highlight key patterns, ranges, and potential data quality issues.
   - Keep it accurate, neutral, and focused on what the data shows.

TARGET DISTRIBUTION:
{target_counts_text}

CATEGORICAL DISTRIBUTIONS (top values):
{cat_counts_text}

SCHEMA:
{schema_text}

NUMERIC STATS:
{numeric_stats_text}

OUTPUT FORMAT:
Return Markdown only, with a top-level header:
# LLM-Generated EDA Summary (Reviewed)
"""

def build_data_dictionary_prompt(
    schema_text: str,
    numeric_stats_text: str,
    cat_counts_text: str,
) -> str:
    return f"""
You are documenting a tabular dataset for a supervised learning project.

TASK:
Draft a data dictionary.
For each column, provide:
- A short plain-language description of what it likely represents.
- Data type: categorical / numeric / indicator / encoded category.
- Any notes about ranges or missingness if visible in the schema/stats.
- Use CATEGORICAL DISTRIBUTIONS to ground statements about skew / dominant categories when available.

CATEGORICAL DISTRIBUTIONS (top values):
{cat_counts_text}

SCHEMA:
{schema_text}

NUMERIC STATS:
{numeric_stats_text}

OUTPUT FORMAT:
Return Markdown only, with a top-level header:
# LLM-Generated Data Dictionary (Reviewed)
"""



def build_model_interpretation_prompt(context: Dict[str, Any]) -> str:
    domain = context.get("domain")
    run_id = context.get("run_id")
    task_type = context.get("task_type")
    primary_metric = context.get("primary_metric", "macro_f1")

    leaderboard = context.get("leaderboard", [])
    report = context.get("classification_report")
    fairness = context.get("fairness_summary")
    top_features = context.get("top_features", [])

    lb_txt = json.dumps(leaderboard[:10], indent=2)
    rep_txt = json.dumps(report, indent=2) if isinstance(report, dict) else str(report)
    fair_txt = json.dumps(fairness, indent=2) if isinstance(fairness, dict) else "null"
    feats_txt = "\n".join(top_features[:20]) if top_features else "(not provided)"

    return f"""
You are summarizing ML model results for a capstone report.
You must only use the provided artifacts below. If something is missing, say so.

PROJECT CONTEXT:
- domain: {domain}
- run_id: {run_id}
- task_type: {task_type}
- primary metric: {primary_metric}

ARTIFACTS (excerpts):
LEADERBOARD (top rows):
{lb_txt}

CLASSIFICATION REPORT (if present):
{rep_txt}

TOP FEATURES (if present):
{feats_txt}

FAIRNESS SUMMARY (if present; JSON):
{fair_txt}

TASK:
Write a short, report-ready interpretation in Markdown with these sections:

## Performance overview
## Error patterns
## Feature insights
## Fairness / ethical notes

Also include 3–5 mitigation recommendations if fairness summary is present.

OUTPUT FORMAT:
Return Markdown only, with a top-level header:
# LLM-Generated Model Output Interpretation (Reviewed)
"""


def generate_eda_summary(
    schema_text: str,
    numeric_stats_text: str,
    target_counts_text: str,
    cat_counts_text: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> GenAIResult:
    return chat_completion(
        SYSTEM_ANALYST,
        build_eda_summary_prompt(schema_text, numeric_stats_text, target_counts_text, cat_counts_text),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def generate_data_dictionary(
    schema_text: str,
    numeric_stats_text: str,
    cat_counts_text: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> GenAIResult:
    return chat_completion(
        SYSTEM_ANALYST,
        build_data_dictionary_prompt(schema_text, numeric_stats_text, cat_counts_text),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def generate_model_interpretation(
    context: Dict[str, Any],
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> GenAIResult:
    return chat_completion(
        SYSTEM_ANALYST,
        build_model_interpretation_prompt(context),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
