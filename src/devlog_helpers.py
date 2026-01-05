from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

# Load environment variables from .env (project root or parent dirs).
# Assumes .env contains: OPENAI_API_KEY=sk-...
load_dotenv(find_dotenv())

_client: OpenAI | None = None

# Compute project root as the parent of src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_LOG_PATH = PROJECT_ROOT / "docs" / "DEV_LOG.md"


def _get_client() -> OpenAI:
    """
    Lazily construct an OpenAI client using the OPENAI_API_KEY from env.
    """
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Please add it to your .env file."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def _build_dev_log_prompt(
    date_str: str,
    session_label: str,
    raw_notes: str,
) -> str:
    """
    Build a prompt to transform rough notes into a structured DEV_LOG.md entry.
    """
    prompt = f"""
You are helping maintain a development log (DEV_LOG.md) for a machine learning capstone project.

I will give you:
- A date string.
- A short session label.
- Some rough bullet notes about what happened in that work session.

Your job:
- Rewrite the notes into a clean markdown log entry with this structure:

## YYYY-MM-DD – [Session label]

### What I planned to do
- ...

### What I actually did
- ...

### Issues / fixes
- ...

### Next steps
- ...

Guidelines:
- Use short, clear bullet points.
- If the notes do not mention something (e.g. no explicit plan), infer reasonable bullets or keep them minimal.
- Do NOT invent complex technical work that is not implied by the notes.
- Keep it professional but simple.
- Output ONLY the markdown for the log entry, no extra commentary.

Here is the information:

DATE: {date_str}
SESSION LABEL: {session_label}

RAW NOTES:
{raw_notes}
"""
    return prompt.strip()


def generate_dev_log_entry(
    raw_notes: str,
    date_str: Optional[str] = None,
    session_label: Optional[str] = None,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Use an LLM to turn rough dev notes into a structured DEV_LOG.md entry.

    Returns:
        markdown string for a single log entry (starting with '## YYYY-MM-DD – ...').
    """
    if date_str is None:
        # Default to today's date in ISO format
        date_str = datetime.today().strftime("%Y-%m-%d")

    if not session_label:
        session_label = "Work session"

    client = _get_client()
    prompt = _build_dev_log_prompt(date_str, session_label, raw_notes)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    content = response.choices[0].message.content
    return content.strip()


def append_dev_log_entry(
    raw_notes: str,
    date_str: Optional[str] = None,
    session_label: Optional[str] = None,
    dev_log_path: Union[str, Path] = DEFAULT_DEV_LOG_PATH,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Generate a structured dev log entry from raw notes and append it to DEV_LOG.md.

    Args:
        raw_notes: Rough bullet notes or free text about the session.
        date_str: Optional explicit date (YYYY-MM-DD). If None, uses today's date.
        session_label: Optional short label, e.g. 'Evening modeling session'.
        dev_log_path: Path to DEV_LOG.md. Defaults to <project_root>/docs/DEV_LOG.md.
        model: LLM model name to use.

    Returns:
        The markdown entry that was appended.
    """
    entry = generate_dev_log_entry(
        raw_notes=raw_notes,
        date_str=date_str,
        session_label=session_label,
        model=model,
    )

    # Normalise path to Path object under project root
    dev_log_path = Path(dev_log_path)

    # Ensure directory exists
    dev_log_dir = dev_log_path.parent
    dev_log_dir.mkdir(parents=True, exist_ok=True)

    # Append entry to DEV_LOG.md with spacing
    if dev_log_path.exists():
        mode = "a"
        prefix = "\n\n"
    else:
        mode = "w"
        prefix = ""

    with dev_log_path.open(mode, encoding="utf-8") as f:
        f.write(prefix + entry)

    return entry
