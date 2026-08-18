import json

from poisson_agent.numerical.setup import Evaluation


def extract_action(text: str | None) -> str:
    if not text:
        return ""

    for line in text.splitlines():
        line = line.strip()

        if line.lower().startswith("action:"):
            return line.split(":", 1)[1].strip()

    return text.strip().splitlines()[0][:40]


def extract_evaluation(result) -> Evaluation:

    # FastMCP/MCP structured result
    if hasattr( result, "structured_content" ) and result.structured_content:
        return Evaluation.model_validate( result.structured_content )

    # Some versions may expose structuredContent
    if hasattr( result, "structuredContent" ) and result.structuredContent:
        return Evaluation.model_validate( result.structuredContent )

    # Fallback: inspect textual content blocks
    if hasattr( result, "content" ):
        for block in result.content:
            if hasattr(block, "text"):
                try:
                    data = json.loads(block.text)
                    return Evaluation.model_validate(data)
                except (json.JSONDecodeError, TypeError):
                    pass

    raise ValueError( f"Could not extract Evaluation from MCP result: {result!r}" )