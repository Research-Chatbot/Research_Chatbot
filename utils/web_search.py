import logging

try:
    from ddgs import DDGS                      # current package name
except ImportError:                            # older installs
    from duckduckgo_search import DDGS

from config.config import WEB_RESULTS

logger = logging.getLogger(__name__)


class WebSearchError(RuntimeError):
    """Raised when the live web search fails, so the UI can tell the user instead of hiding it."""


def web_search(query: str, max_results: int = WEB_RESULTS) -> list[dict]:
    """
    Live DuckDuckGo search — no API key needed.
    Returns [{"title", "content", "url"}]. Raises WebSearchError on failure
    (errors are never passed to the LLM disguised as a search result).
    """
    try:
        raw = DDGS().text(query, max_results=max_results) or []
    except Exception as e:
        logger.warning("Web search failed for %r: %s", query, e)
        raise WebSearchError(str(e)) from e

    results = []
    for r in raw:
        url = (r.get("href") or "").strip()
        if not url.startswith(("http://", "https://")):   # drop anything that isn't a normal web link
            continue
        results.append({
            "title":   (r.get("title") or url).strip(),
            "content": (r.get("body") or "")[:500],
            "url":     url,
        })
    return results
