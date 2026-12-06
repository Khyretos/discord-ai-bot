# model_styles.py
from typing import Any, Dict, List

# Each style defines:
# - system_template: name of the prompt template in PROMPTS dict
# - user_wrapper: function to wrap user message (optional)
# - assistant_wrapper: function to wrap assistant message (optional)
# - final_wrapper: function to wrap the entire conversation (optional)
# - requires_chatml: if True, the whole conversation should be wrapped in ChatML tokens

STYLE_CONFIGS = {
    "default": {
        "system_template": "ROLEPLAY_SYSTEM_DEFAULT",
        "requires_chatml": False,
    },
    "chatml": {
        "system_template": "ROLEPLAY_SYSTEM_CHATML",  # but this is just a wrapper, we need to embed the actual system content
        "user_wrapper": lambda msg: f"<|im_start|>user\n{msg}<|im_end|>",
        "assistant_wrapper": lambda msg: f"<|im_start|>assistant\n{msg}<|im_end|>",
        "requires_chatml": True,
    },
    "muse": {
        # Muse expects user actions prefixed with '>'
        "system_template": "ROLEPLAY_SYSTEM_CHATML",
        "user_wrapper": lambda msg: f"<|im_start|>user\n> {msg}<|im_end|>",
        "assistant_wrapper": lambda msg: f"<|im_start|>assistant\n{msg}<|im_end|>",
        "requires_chatml": True,
    },
    "impish": {
        # Impish uses SICAtxt for character card, and ChatML for conversation
        "system_template": "ROLEPLAY_SYSTEM_SICATXT",  # character card format
        "user_wrapper": lambda msg: f"<|im_start|>user\n{msg}<|im_end|>",
        "assistant_wrapper": lambda msg: f"<|im_start|>assistant\n{msg}<|im_end|>",
        "requires_chatml": True,
    },
}


def format_system_prompt(
    style: str, char_data: Dict[str, Any], prompts: Dict[str, str]
) -> str:
    """Build the system prompt for a given style."""
    config = STYLE_CONFIGS.get(style, STYLE_CONFIGS["default"])
    template_name = config["system_template"]
    template = prompts.get(template_name, prompts.get("ROLEPLAY_SYSTEM_DEFAULT"))

    # Extract relevant fields from char_data (handle v2 format)
    if "data" in char_data and isinstance(char_data["data"], dict):
        data = char_data["data"]
    else:
        data = char_data

    name = data.get("name", "Character")
    description = data.get("description", "")
    personality = data.get("personality", "")
    scenario = data.get("scenario", "")
    example = data.get("mes_example", "")

    # For SICAtxt, we need to format differently
    if style == "impish":
        return template.format(
            name=name,
            description=description,
            personality=personality,
            example=example[:200],  # limit example length
        )
    else:
        return template.format(
            name=name,
            description=description,
            personality=personality,
            scenario=scenario,
        )


def apply_style_to_messages(
    style: str, messages: List[Dict], prompts: Dict[str, str]
) -> List[Dict]:
    """
    Convert a list of standard messages (role, content) into the style‑specific format.
    Returns a new list of messages (or a single message if the style requires a full wrapper).
    """
    config = STYLE_CONFIGS.get(style, STYLE_CONFIGS["default"])
    if not config.get("requires_chatml", False):
        # No special formatting, return as is
        return messages

    # Build a single user message containing the entire conversation wrapped in ChatML
    # This is a common approach for models that expect a single prompt string.
    # We'll create a string and then return it as a single user message.
    conversation_parts = []
    for msg in messages:
        if msg["role"] == "system":
            # System message should be wrapped with ChatML system token
            conversation_parts.append(f"<|im_start|>system\n{msg['content']}<|im_end|>")
        elif msg["role"] == "user":
            # Use user wrapper if defined, else default
            wrapper = config.get(
                "user_wrapper", lambda x: f"<|im_start|>user\n{x}<|im_end|>"
            )
            conversation_parts.append(wrapper(msg["content"]))
        elif msg["role"] == "assistant":
            wrapper = config.get(
                "assistant_wrapper", lambda x: f"<|im_start|>assistant\n{x}<|im_end|>"
            )
            conversation_parts.append(wrapper(msg["content"]))
    # Add final assistant prompt to indicate we want a response
    conversation_parts.append("<|im_start|>assistant\n")
    combined = "\n".join(conversation_parts)
    return [{"role": "user", "content": combined}]
