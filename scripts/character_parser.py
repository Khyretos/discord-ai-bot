import base64
import json
import logging
from io import BytesIO
from typing import Any, Dict, Optional

# Try to import pypng for more reliable PNG chunk reading (optional but recommended)
try:
    import png

    HAS_PYPNG = True
except ImportError:
    HAS_PYPNG = False

from PIL import Image

logger = logging.getLogger(__name__)


def try_parse_json(data_str: str) -> Optional[Dict[str, Any]]:
    """Attempt to parse JSON, with a fallback to fix missing closing brace."""
    # Remove any surrounding whitespace
    data_str = data_str.strip()
    try:
        return json.loads(data_str)
    except json.JSONDecodeError as e:
        # If the error is at the end, maybe missing a brace
        if e.msg == "Expecting value" and e.pos == len(data_str):
            try:
                return json.loads(data_str + "}")
            except:
                pass
        # Also try appending a closing brace if it's missing at the very end
        if data_str and data_str[-1] != "}":
            try:
                return json.loads(data_str + "}")
            except:
                pass
        # Try stripping control characters (rare)
        import re

        cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", data_str)
        if cleaned != data_str:
            try:
                return json.loads(cleaned)
            except:
                pass
    return None


def extract_with_pillow(image_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Extract character data using Pillow."""
    try:
        img = Image.open(BytesIO(image_bytes))
        logger.info(f"Pillow: format={img.format}, mode={img.mode}, size={img.size}")

        # Check all text chunks
        if hasattr(img, "text") and img.text:
            logger.info(f"Pillow: found text keys: {list(img.text.keys())}")
        if "chara" in img.info:
            logger.info("Pillow: found 'chara' in img.info")
            return img.info["chara"]
        # Also check text attribute (some images store there)
        if hasattr(img, "text") and "chara" in img.text:
            logger.info("Pillow: found 'chara' in img.text")
            return img.text["chara"]
        # Try case-insensitive
        for key in img.info:
            if key.lower() == "chara":
                logger.info(f"Pillow: found case-insensitive key '{key}'")
                return img.info[key]
        for key in getattr(img, "text", {}):
            if key.lower() == "chara":
                logger.info(f"Pillow: found case-insensitive key '{key}' in text")
                return img.text[key]
    except Exception as e:
        logger.warning(f"Pillow extraction failed: {e}")
    return None


def extract_with_pypng(image_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Extract character data using pypng (more reliable for tEXt chunks)."""
    if not HAS_PYPNG:
        return None
    try:
        reader = png.Reader(bytes=image_bytes)
        chunks = list(reader.chunks())
        for chunk_type, chunk_data in chunks:
            if chunk_type == b"tEXt":
                # tEXt chunk format: keyword + null byte + text
                try:
                    # Decode as latin-1 first (PNG spec), then maybe utf-8
                    decoded = chunk_data.decode("latin-1")
                    if "\x00" in decoded:
                        keyword, text = decoded.split("\x00", 1)
                        if keyword.lower() == "chara":
                            logger.info(f"pypng: found 'chara' chunk")
                            return text
                except:
                    continue
    except Exception as e:
        logger.warning(f"pypng extraction failed: {e}")
    return None


def extract_character_card(image_bytes: bytes) -> Dict[str, Any]:
    """
    Extract character data from a PNG image (SillyTavern format).
    Returns empty dict if not found, logs details.
    """
    # Try with Pillow first
    chunk_data = extract_with_pillow(image_bytes)
    if not chunk_data and HAS_PYPNG:
        # Fallback to pypng
        chunk_data = extract_with_pypng(image_bytes)

    if not chunk_data:
        logger.warning("No 'chara' chunk found in image")
        return {}

    logger.info(f"Raw chunk data length: {len(chunk_data)}")
    logger.debug(f"Raw chunk data (first 200 chars): {chunk_data[:200]}")

    # Try parsing as JSON directly
    parsed = try_parse_json(chunk_data)
    if parsed:
        logger.info("Successfully parsed JSON directly")
        return flatten_card(parsed)

    # Try base64 decode
    try:
        # Remove any whitespace that might be in the base64 string
        cleaned = "".join(chunk_data.split())
        # Add padding if needed
        missing_padding = len(cleaned) % 4
        if missing_padding:
            cleaned += "=" * (4 - missing_padding)
        decoded = base64.b64decode(cleaned).decode("utf-8")
        logger.info(f"Base64 decoded, length {len(decoded)}")
        parsed = try_parse_json(decoded)
        if parsed:
            logger.info("Successfully parsed after base64 decode")
            return flatten_card(parsed)
    except Exception as e:
        logger.warning(f"Base64 decode failed: {e}")

    logger.warning("All parsing attempts failed")
    return {}


def flatten_card(card: Dict[str, Any]) -> Dict[str, Any]:
    """Bring a V2/V3 card's fields (kept under "data") to the top level.

    SillyTavern writes the fields twice (top level and "data"), but other tools
    write V2/V3 cards with only "data", and the bot reads the top level. Values
    in "data" win; a top-level value stays where "data" leaves it empty.
    """
    data = card.get("data")
    if not isinstance(data, dict):
        return card
    flat = {k: v for k, v in card.items() if k != "data"}
    for key, value in data.items():
        if value not in ("", None, [], {}) or key not in flat:
            flat[key] = value
    return flat


def build_roleplay_system_prompt(char_data: Dict[str, Any]) -> str:
    """
    Convert character card data into a concise system prompt.
    """
    # Use v2 format if present
    if "data" in char_data and isinstance(char_data["data"], dict):
        data = char_data["data"]
    else:
        data = char_data

    name = data.get("name", "Character")
    description = data.get("description", "")
    personality = data.get("personality", "")
    scenario = data.get("scenario", "")
    first_mes = data.get("first_mes", "")
    mes_example = data.get("mes_example", "")

    # Build a compact prompt
    parts = [f"You are {name}."]
    if description:
        parts.append(description)
    if personality:
        parts.append(f"Personality: {personality}")
    if scenario:
        parts.append(f"Scenario: {scenario}")
    if mes_example:
        example_lines = mes_example.split("\n")[:2]
        parts.append("Example: " + " ".join(example_lines))

    # Formatting and flow instructions
    parts.append(
        "IMPORTANT FORMATTING RULES:\n"
        "- Your response should be a single, coherent paragraph.\n"
        "- Start with your character's spoken dialogue, enclosed in **double quotes** and made **bold**.\n"
        "- Then describe any actions, internal thoughts, or reactions in *italics*.\n"
        "- Use __**bold underline**__ for keywords that need extra emphasis.\n"
        "- Keep it concise and natural. Avoid repeating yourself.\n"
        "- Do not include any meta‑commentary or analysis. Only act as the character."
    )

    parts.append(
        f"Now continue as {name}. Stay in character, never break the fourth wall."
    )
    return "\n".join(parts)
