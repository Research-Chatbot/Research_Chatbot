"""
Decides what to search for before retrieval:
  • small talk ("hi", "thanks") → no search at all
  • overview/summary ("what is this document about?") → sample opening/key chunks directly
  • follow-ups ("explain that more") → rewritten into a standalone query
"""
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from models.llm import get_rewrite_model

logger = logging.getLogger(__name__)

_SMALL_TALK = re.compile(
    r"^\s*(hi+|hello+|hey+|hiya|yo|thanks?|thank you( so much)?|thx|ty|ok(ay)?|cool|great|nice|"
    r"bye|goodbye|see you|good (morning|afternoon|evening|night))[\s!.,:)]*$",
    re.IGNORECASE,
)

_DOC_NOUN = (
    r"(?:paper|papers|document|documents|doc|docs|pdf|pdfs|file|files|resume|cv|report|reports|article|articles)"
)
_OVERVIEW_QUERY = re.compile(
    rf"^\s*(?:"
    rf"(?:(?:can|could)\s+you\s+|please\s+)?(?:give\s+(?:me\s+)?(?:a|an)\s+)?(?:brief\s+|short\s+|quick\s+|detailed\s+)?"
    rf"(?:summary|overview|abstract|tldr|tl;dr|gist|highlights|key\s+(?:points|takeaways|findings))"
    rf"(?:\s+(?:of|for)\s+(?:this|the|these|all|my|uploaded)(?:\s+uploaded)?\s+{_DOC_NOUN})?"
    rf"|(?:(?:can|could)\s+you\s+|please\s+)?(?:summarize|summarise|explain|describe|outline|review)"
    rf"\s+(?:this|the|these|all|my|uploaded)(?:\s+uploaded)?\s+{_DOC_NOUN}"
    rf"|what(?:'s|\s+is|\s+are)\s+(?:this|the|these|my|uploaded)(?:\s+uploaded)?\s+{_DOC_NOUN}\s+(?:about|covering|discussing)"
    rf"|what\s+does\s+(?:this|the)(?:\s+uploaded)?\s+{_DOC_NOUN}\s+(?:cover|discuss|contain|say)"
    rf"|tell\s+me\s+about\s+(?:this|the|these|my|uploaded)(?:\s+uploaded)?\s+{_DOC_NOUN}"
    rf"|which\s+{_DOC_NOUN}\s+(?:are|have\s+been)\s+uploaded"
    rf")[\s?!.,]*$",
    re.IGNORECASE,
)

_REWRITE_INSTRUCTIONS = """You rewrite the user's latest message into a standalone search query.
Use the conversation to resolve references like "it", "that", "this paper", "the second point".
Keep key technical terms. If the message is already standalone, return it unchanged.
Output only the query — no quotes, no explanation."""


def is_small_talk(text: str) -> bool:
    return bool(_SMALL_TALK.match(text))


def is_overview_query(text: str) -> bool:
    """True when the user asks what the uploaded document(s) are about or requests a summary."""
    return bool(_OVERVIEW_QUERY.match(text))


def rewrite_followup(question: str, previous_messages: list[dict]) -> str:
    """
    Returns a standalone version of `question` for retrieval and web search.
    Falls back to the original question if there is no history or the call fails.
    """
    prior = [m for m in previous_messages if m.get("role") in ("user", "assistant")][-6:]
    if not prior:
        return question

    conversation = "\n".join(f"{m['role'].upper()}: {m['content'][:500]}" for m in prior)
    try:
        rewritten = get_rewrite_model().invoke([
            SystemMessage(content=_REWRITE_INSTRUCTIONS),
            HumanMessage(content=f"Conversation:\n{conversation}\n\nLatest message: {question}"),
        ]).content.strip().strip('"').strip()
    except Exception as e:
        logger.warning("Query rewrite failed, using original question: %s", e)
        return question

    if not rewritten or len(rewritten) > 300:
        return question
    logger.info("Rewrote %r → %r", question, rewritten)
    return rewritten
