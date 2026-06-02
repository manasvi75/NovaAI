"""
gemini_service.py
Gemini API interaction:
- Streaming response generation
- Multimodal content (text + image)
- Conversation history management
- Error handling for API failures
"""

import time
import logging
from typing import Optional, Generator

logger = logging.getLogger(__name__)

# ── Error types we handle ─────────────────────────────────────────────────────

class GeminiError(Exception):
    """Base class for Gemini API errors."""
    pass

class GeminiRateLimitError(GeminiError):
    pass

class GeminiAuthError(GeminiError):
    pass

class GeminiContentError(GeminiError):
    pass


def _classify_error(e: Exception) -> GeminiError:
    """Map raw API exceptions to friendly GeminiError subclasses."""
    msg = str(e).lower()
    if any(k in msg for k in ("429", "quota", "rate limit", "resource_exhausted")):
        return GeminiRateLimitError("Rate limit reached. Please wait a moment and try again.")
    if any(k in msg for k in ("401", "403", "api_key", "invalid key", "unauthenticated", "permission")):
        return GeminiAuthError("Invalid or missing Gemini API key. Check Settings → API Key.")
    if any(k in msg for k in ("safety", "blocked", "finish_reason", "harm")):
        return GeminiContentError("Response blocked by Gemini safety filters. Try rephrasing your message.")
    return GeminiError(f"Gemini API error: {e}")


# ── Retry helper ──────────────────────────────────────────────────────────────

def _with_retry(fn, retries: int = 2, delay: float = 2.0):
    """
    Call fn(). On GeminiRateLimitError, retry up to `retries` times
    with exponential backoff. Other errors are raised immediately.
    """
    for attempt in range(retries + 1):
        try:
            return fn()
        except GeminiRateLimitError:
            if attempt < retries:
                time.sleep(delay * (2 ** attempt))
            else:
                raise
        except GeminiError:
            raise
        except Exception as e:
            raise _classify_error(e) from e


# ── Public API ────────────────────────────────────────────────────────────────

def stream_gemini_response(
    client,
    chat_history: list[dict],
    system_instruction: str,
) -> Generator[str, None, None]:
    """
    Streaming generator — yields text chunks as they arrive from Gemini.
    Yields a user-friendly error message string on failure (never raises),
    so st.write_stream() always receives a complete generator.
    """
    from google.genai import types

    contents = _build_contents(chat_history)

    try:
        stream = _with_retry(lambda: client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            ),
        ))
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    except GeminiRateLimitError as e:
        logger.warning("Rate limit hit: %s", e)
        yield f"\n\n⚠️ **Rate limit reached.** Please wait a few seconds and try again."
    except GeminiAuthError as e:
        logger.error("Auth error: %s", e)
        yield f"\n\n🔑 **API key error.** Go to Settings and check your Gemini API key."
    except GeminiContentError as e:
        logger.warning("Content blocked: %s", e)
        yield f"\n\n🚫 **Message blocked by safety filter.** Try rephrasing your question."
    except Exception as e:
        logger.exception("Unexpected Gemini error")
        yield f"\n\n❌ **Unexpected error:** {e}\n\nPlease try again."


def get_gemini_response(
    client,
    chat_history: list[dict],
    system_instruction: str,
) -> str:
    """Non-streaming response (used for image analysis and batch tasks)."""
    from google.genai import types

    contents = _build_contents(chat_history)

    try:
        response = _with_retry(lambda: client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            ),
        ))
        return response.text or "I could not generate a response. Please try again."

    except GeminiRateLimitError:
        return "⚠️ Rate limit reached. Please wait a moment and try again."
    except GeminiAuthError:
        return "🔑 API key error. Go to Settings and check your Gemini API key."
    except GeminiContentError:
        return "🚫 Response blocked by safety filters. Try rephrasing your message."
    except Exception as e:
        logger.exception("Unexpected Gemini error in get_gemini_response")
        return f"❌ Unexpected error: {e}"


def stream_with_image(
    client,
    image_bytes: bytes,
    mime_type: str,
    user_question: str,
    chat_history: list[dict],
    system_instruction: str,
) -> Generator[str, None, None]:
    """
    Stream a response for a user question about an uploaded image.
    Injects the image into the latest user turn.
    """
    from google.genai import types

    # Build history without last user turn (we'll rebuild it with the image)
    contents = _build_contents(chat_history[:-1]) if len(chat_history) > 1 else []

    # Add the image + question as the current user turn
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                types.Part.from_text(text=user_question),
            ],
        )
    )

    try:
        stream = _with_retry(lambda: client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            ),
        ))
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    except GeminiRateLimitError:
        yield "\n\n⚠️ **Rate limit reached.** Please wait a few seconds and try again."
    except GeminiAuthError:
        yield "\n\n🔑 **API key error.** Go to Settings and check your Gemini API key."
    except GeminiContentError:
        yield "\n\n🚫 **Image response blocked by safety filter.** Try a different image or question."
    except Exception as e:
        logger.exception("Unexpected error in stream_with_image")
        yield f"\n\n❌ **Unexpected error:** {e}\n\nPlease try again."


# ── Internal helper ───────────────────────────────────────────────────────────

def _build_contents(chat_history: list[dict]) -> list:
    """Convert chat history dicts to Gemini Content objects."""
    from google.genai import types

    return [
        types.Content(
            role="user" if msg["role"] == "user" else "model",
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in chat_history
    ]
