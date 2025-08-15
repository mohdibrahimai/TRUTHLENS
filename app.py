"""
TruthLens application entry point.

This script defines a Gradio interface that exposes the TruthLens pipeline
to end users.  It accepts a short claim and returns a "context card"
organising evidence into supporting, contradictory and neutral
categories.  Each sentence is accompanied by a citation link to the
underlying Wikipedia page.  A summary table of per-source counts is
also displayed to help users understand which sources contribute most
evidence and in which direction.

To run the application locally for development:

```
pip install -r requirements.txt
python app.py
```

Once deployed on a platform such as Hugging Face Spaces, the server
will automatically launch and serve the interface.  See the README.md
for additional details.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import gradio as gr  # type: ignore
import pandas as pd  # type: ignore

from src.pipeline import process_claim

logger = logging.getLogger(__name__)


def build_context_sections(result: Dict[str, List[Dict[str, str]]]) -> Tuple[str, str, str, pd.DataFrame]:
    """Construct formatted markdown and a summary table from pipeline output.

    Parameters
    ----------
    result:
        The dictionary returned by :func:`process_claim` containing lists
        of evidence and source counts.

    Returns
    -------
    Tuple[str, str, str, pandas.DataFrame]
        ``(support_md, contradict_md, neutral_md, summary_df)``
        where each of the first three strings contains markdown for
        evidence in that category.  The DataFrame summarises counts per
        source URL.
    """
    # Prepare citation numbers globally across all categories
    idx = 1
    def format_entries(entries: List[Dict[str, str]]) -> str:
        nonlocal idx
        md_lines: List[str] = []
        for entry in entries:
            sent = entry.get("sentence", "").strip()
            source = entry.get("source", "")
            # Use superscript numbers for citations
            citation = f"<sup>{idx}</sup>"
            md_lines.append(f"- {sent} {citation}([link]({source}))")
            idx += 1
        return "\n".join(md_lines) if md_lines else "No evidence found."

    support_md = format_entries(result.get("support", []))
    contradict_md = format_entries(result.get("contradict", []))
    neutral_md = format_entries(result.get("neutral", []))

    # Build summary DataFrame from source counts
    source_counts = result.get("sources", {})
    if source_counts:
        rows = []
        for source, counts in source_counts.items():
            rows.append({
                "source": source,
                "support": counts.get("support", 0),
                "contradict": counts.get("contradict", 0),
                "neutral": counts.get("neutral", 0),
            })
        df = pd.DataFrame(rows).sort_values(by=["support", "contradict", "neutral"], ascending=False)
    else:
        df = pd.DataFrame(columns=["source", "support", "contradict", "neutral"])

    return support_md, contradict_md, neutral_md, df


def infer(claim: str) -> Tuple[str, str, str, pd.DataFrame]:
    """Run the pipeline on a claim and return formatted outputs.

    This function wraps the pipeline to be used in the Gradio interface.
    It also logs any exceptions and returns empty sections in case of
    error to avoid crashing the UI.
    """
    try:
        result = process_claim(claim)
        return build_context_sections(result)
    except Exception as exc:
        logger.exception("Error processing claim: %s", exc)
        # Return empty results with an informative message
        empty_df = pd.DataFrame(columns=["source", "support", "contradict", "neutral"])
        msg = f"An error occurred while processing the claim. Please try again later. ({exc})"
        return msg, msg, msg, empty_df


def create_interface() -> gr.Blocks:
    """Create and return the Gradio UI."""
    with gr.Blocks(title="TruthLens – Multi-perspective Context Engine") as demo:
        gr.Markdown(
            """
            # TruthLens
            Enter a short claim below to generate a context card that shows
            supporting, contradictory and neutral evidence from Wikipedia.
            Evidence sentences are quoted verbatim with citations so you
            can verify the sources yourself.
            """
        )
        with gr.Row():
            claim_input = gr.Textbox(
                label="Claim",
                placeholder="e.g. Electric vehicles reduce CO₂ emissions vs gasoline cars",
                lines=2,
            )
        submit_btn = gr.Button("Generate Context Card")
        with gr.Row():
            support_output = gr.Markdown(label="Supporting Evidence")
            contradict_output = gr.Markdown(label="Contradictory Evidence")
            neutral_output = gr.Markdown(label="Related / Neutral Evidence")
        summary_df = gr.Dataframe(
            headers=["source", "support", "contradict", "neutral"],
            datatype=["str", "number", "number", "number"],
            label="Summary of Sources",
        )

        submit_btn.click(
            infer,
            inputs=[claim_input],
            outputs=[support_output, contradict_output, neutral_output, summary_df],
        )
    return demo


def main() -> None:
    """Launch the Gradio app."""
    demo = create_interface()
    # When running locally, we listen on all interfaces for easier testing
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()