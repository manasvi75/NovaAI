"""
image_service.py
Handles image uploads:
- Gemini Vision analysis (object detection, OCR, chart/UI explanation)
- Generates a detailed text description for embedding in the knowledge base
- Supports PNG, JPG, JPEG, WEBP
"""

import base64
import io
from pathlib import Path

SUPPORTED_FORMATS = {"png", "jpg", "jpeg", "webp"}

MIME_MAP = {
    "png":  "image/png",
    "jpg":  "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}

# System prompt for image analysis
IMAGE_ANALYSIS_PROMPT = """You are a highly capable multimodal AI assistant.
Analyze this image in detail. Cover ALL of the following that apply:

1. Overall description — what is shown in the image
2. Text / OCR — extract any visible text word for word
3. Objects — list and describe objects, people, or elements present
4. Charts/Graphs — if present, describe axes, values, trends, and conclusions
5. UI/Screenshots — if a UI, describe each component, buttons, labels, and layout
6. Diagrams — explain the structure, flow, or relationships shown
7. Colors and visual style — briefly note dominant colors, style
8. Key insights — most important information conveyed by the image

Be thorough and specific. This description will be stored as searchable knowledge."""


def _image_to_base64(image_bytes: bytes) -> str:
    return base64.standard_b64encode(image_bytes).decode("utf-8")


def _get_mime_type(filename: str) -> str:
    ext = Path(filename).suffix.lstrip(".").lower()
    return MIME_MAP.get(ext, "image/jpeg")


def analyze_image(client, image_bytes: bytes, filename: str, user_question: str = "") -> str:
    """
    Send image to Gemini Vision for detailed analysis.
    If user_question is provided, answers that specific question about the image.
    Returns the full text response.
    """
    from google.genai import types

    mime_type = _get_mime_type(filename)
    b64 = _image_to_base64(image_bytes)

    if user_question:
        prompt = (
            f"The user asks: \"{user_question}\"\n\n"
            "Answer the question based on this image. "
            "Also include any relevant text visible in the image."
        )
    else:
        prompt = IMAGE_ANALYSIS_PROMPT

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime_type),
                        types.Part.from_text(text=prompt),
                    ],
                )
            ],
        )
        return response.text or "No description generated."
    except Exception as e:
        raise RuntimeError(f"Image analysis failed: {e}") from e


def generate_image_summary(client, image_bytes: bytes, filename: str) -> str:
    """
    Generate a comprehensive text summary of an image for embedding.
    This summary is stored in the knowledge base so users can query it later.
    """
    return analyze_image(client, image_bytes, filename)
