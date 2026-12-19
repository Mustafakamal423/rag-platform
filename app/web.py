"""Web search through Tavily. Only the text passed to `search` leaves this machine for it."""
import json
import urllib.error
import urllib.request

from . import config

URL = "https://api.tavily.com/search"


class WebUnavailable(Exception):
    pass


def available():
    return bool(config.TAVILY_API_KEY)


def search(query, limit=5):
    """Returns [{title, url, text}] with http(s) links only."""
    if not available():
        raise WebUnavailable("web search is not set up")
    body = json.dumps({"query": query[:400], "max_results": limit, "search_depth": "basic"}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json",
                                                 "Authorization": f"Bearer {config.TAVILY_API_KEY}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310 - fixed https host
            data = json.load(response)
    except urllib.error.HTTPError as error:
        reason = {401: "the search key was rejected", 429: "too many searches, try again shortly",
                  432: "the monthly search limit is used up"}.get(error.code, f"search failed ({error.code})")
        raise WebUnavailable(reason) from error
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise WebUnavailable("could not reach the search service") from error
    return [{"title": str(r.get("title") or r["url"])[:200], "url": r["url"], "text": str(r.get("content") or "")[:1500]}
            for r in data.get("results", [])
            if isinstance(r.get("url"), str) and r["url"].startswith(("https://", "http://"))][:limit]
