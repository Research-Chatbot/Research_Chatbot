"""
Decides what to search for before retrieval:
  • small talk ("hi", "thanks") → no search at all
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

_REWRITE_INSTRUCTIONS = """You rewrite the user's latest message into a standalone search query.
Use the conversation to resolve references like "it", "that", "this paper", "the second point".
Keep key technical terms. If the message is already standalone, return it unchanged.
Output only the query — no quotes, no explanation."""


def is_small_talk(text: str) -> bool:
    return bool(_SMALL_TALK.match(text))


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
