"""Gemini REST client (stdlib only). Retries on transient errors and reports token usage for cost tracking."""
import json
import time
import urllib.error
import urllib.request

from . import config


class LLMUnavailable(Exception):
    pass


def available():
    return bool(config.GEMINI_API_KEY)


def generate(system, prompt, max_tokens=900, temperature=0.1, as_json=False):
    """Returns (text, tokens_in, tokens_out)."""
    if not available():
        raise LLMUnavailable("no GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent"
    generation = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if as_json:
        generation["responseMimeType"] = "application/json"
    body = json.dumps({"systemInstruction": {"parts": [{"text": system}]},
                       "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                       "generationConfig": generation}).encode()
    headers = {"Content-Type": "application/json", "x-goog-api-key": config.GEMINI_API_KEY}
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, body, headers)
            with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310 - fixed https host
                data = json.load(response)
            parts = data["candidates"][0]["content"]["parts"]
            usage = data.get("usageMetadata", {})
            return ("".join(p.get("text", "") for p in parts).strip(),
                    usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 503) or attempt == 3:
                raise LLMUnavailable(f"Gemini returned HTTP {error.code}") from error
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as error:
            if attempt == 3:
                raise LLMUnavailable(str(error)) from error
        time.sleep(2 ** attempt)
    raise LLMUnavailable("retries exhausted")


def cost(tokens_in, tokens_out):
    return round(tokens_in * config.PRICE_IN_PER_M / 1e6 + tokens_out * config.PRICE_OUT_PER_M / 1e6, 6)
