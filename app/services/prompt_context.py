"""Keep stable persona and memory text ahead of per-turn context for caching."""

import re

CONTINUITY_HEADER = "Possible connections to earlier conversations. "
RAG_HEADER = (
    "\n\n### RELEVANT EPISODIC MEMORY FOR THIS TURN ###\n"
    "(The following facts, entities, and conversation excerpts were retrieved "
    "from the user's memory based on the current conversation context. "
    "Use them if relevant.)\n\n"
)
_CURRENT_TIME = re.compile(r"^Current date and time: [^\n]*$", re.MULTILINE)


def split_system_context(instructions: str, compilation: str | None = None) -> tuple[str, str]:
    """Concatenate both parts verbatim to recover the original system message."""
    # Cortex adds this exact delimiter; retain the retrieved text verbatim.
    stable, separator, recalled = instructions.partition(RAG_HEADER)
    dates = _CURRENT_TIME.findall(stable)
    stable = _CURRENT_TIME.sub("", stable).strip()
    prefix = "\n\n".join(part for part in (stable, compilation) if part)
    suffix = "\n\n".join(part for part in (*dates, (separator + recalled).strip()) if part)
    return prefix, ("\n\n" + suffix if prefix and suffix else suffix)


def assemble_system_context(instructions: str, compilation: str | None = None) -> str:
    return "".join(split_system_context(instructions, compilation))
