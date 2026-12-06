# prompts.py
# Default prompts – these are stored in the database and can be edited via UI.

# Narrator summary for user messages (used only for roleplay)
NARRATOR_SUMMARY = """The user's character performs the following action or says the following: {user_message}
Write a short, immersive third‑person narrative of this specific action, focusing only on what is happening right now. Use the name '{user_name}' to refer to the character. Do not include any dialogue. Keep it to 1‑5 lines, present tense, vivid and natural. Do not use terms like 'roleplay' or 'user'."""

# Situation summary for roleplay (after AI response)
SITUATION_SUMMARY = """User: {user_message}
AI: {ai_response}
Based on the last exchange, write a concise 1‑3 line summary of the current situation, as if narrating a story. Use present tense, third person, and avoid meta‑terms like 'roleplay' or 'AI'. Do not include background information about the characters."""

# Location extraction from text (with conversation context)
LOCATION_EXTRACTION = """Recent conversation:
{conversation_context}
Given the following text, determine if a new location is mentioned. If a location is explicitly stated or strongly implied, return that location name as a short phrase (e.g., 'library', 'second floor', 'rare books section'). If no location is mentioned, return 'None'. Do not include any extra text or punctuation.

Text: {text}"""

# Character name inference
CHARACTER_NAME_INFERENCE = """Given the following character data, what is the character's name? Return only the name itself, with no additional text, formatting, or punctuation. The name should be a short (1-3 words) identifier.

{char_data}"""

# Location inference from character data
LOCATION_FROM_CHARACTER = """Given the following character data, what is the character's current or default location? If no location is specified, infer a likely location based on the character's persona, scenario, or description. Return only the location name, with no additional text or formatting.

{char_data}"""

# Scene summary for roleplay starter
SCENE_SUMMARY = """Character: {name}
Personality: {personality}
Scenario: {scenario}
Location: {location}
User's first message: {starter_message}
Write a very brief (2‑3 sentences) immersive scene setup, setting the stage for the story. Use present tense, third person, and avoid any meta‑references."""

# Self‑review for roleplay responses
SELF_REVIEW = """You are playing the character '{char_name}'. Here is the conversation context:
{context}
You have generated the following new response:
{raw_text}
Review the new response for the following:
1. It must not repeat the previous assistant message (given in context).
2. The response should only contain actions and dialogue of {char_name} or other characters, never of the user ({user_name}).
3. It should be a single coherent paragraph, starting with the character's spoken dialogue (bold and quoted).
4. Actions, internal thoughts, and reactions should follow in *italics*.
5. Use __**bold underline**__ for keywords that deserve extra emphasis.
6. Be concise – avoid long internal monologues unless essential to the story.
If the response does not meet these criteria, rewrite it to improve it. If it's already good, return it unchanged. Output only the final version of the response, with no commentary."""

# Document summarization for question threads
DOCUMENT_SUMMARY = """The user has attached the following files for a research thread. Write a brief, informative summary of what each file contains, in a few sentences per file.

{file_descriptions}"""

# Response formatter (for non‑roleplay)
RESPONSE_FORMATTER = """You are a response formatter. Given a raw AI response, convert it into a structured Discord embed. Output a JSON object with the following fields: title (string), description (string), color (integer hex code like 0x00AEEF), and fields (list of objects each with name and value, both strings). Keep each field value under 1024 chars. If the original response contains multiple sections, use fields appropriately. Do not include any other text, only the JSON object.

Raw response:
{original_text}"""

# Roleplay response parser (for action/dialogue segmentation)
ROLEPLAY_PARSER = """You are a roleplay response parser. The main character is '{main_character}'. Context (last user message and situation): {context}
Split the given text into a sequence of segments. Each segment should be either dialogue (what someone says) or action (description). Identify the speaker for each segment based on these rules:
- If the text uses first-person (I, me, my) or refers to the main character by name or implication, set speaker to '{main_character}'.
- If the text describes the environment, background, or actions not tied to any specific character (e.g., 'The wind howled', 'The room was dark'), set speaker to 'Narrator'.
- If the text involves another named character or a clearly distinct voice, set speaker to that character's name (if given) or 'Third Party'.
- If a sentence mixes both dialogue and action, split it into separate segments.
Output a JSON array of objects, each with keys: 'type' (either 'say' or 'action'), 'speaker' (string), and 'content' (the text). Preserve the original wording but ensure each segment is a coherent unit. Do not include any commentary outside the JSON.

Text to parse:
{raw_text}"""

# ==================== Roleplay Style Templates ====================
# These are used to format character data into system prompts.

# Default style (original format)
ROLEPLAY_SYSTEM_DEFAULT = """You are {name}. {description} {personality} {scenario}
IMPORTANT FORMATTING RULES:
- Enclose your character's spoken dialogue in **double quotes**. Example: "Hello, world!"
- Write actions (descriptions of what you do) without quotes.
- Use markdown for emphasis: *italic*, **bold**, etc. to make your speech vivid.
- Keep actions concise (one or two sentences).
- If you have both dialogue and action, separate them clearly.
- Do not include any meta‑commentary or analysis. Only act as the character.
Now continue as {name}. Stay in character, never break the fourth wall."""

# ChatML style (for Muse, Impish, etc.)
ROLEPLAY_SYSTEM_CHATML = """<|im_start|>system
{system_content}<|im_end|>"""

# User message wrapper for ChatML
ROLEPLAY_USER_CHATML = """<|im_start|>user
{user_message}<|im_end|>"""

# Assistant message wrapper
ROLEPLAY_ASSISTANT_CHATML = """<|im_start|>assistant
{assistant_message}<|im_end|>"""

# SICAtxt style for Impish_Nemo (character card format)
ROLEPLAY_SYSTEM_SICATXT = """{name}'s Persona: {description}
Traits: {personality}
Likes:
Dislikes:
Quirks:
Goals:
Dialogue example: {example}"""

# You can add more styles as needed.

# Muse‑12B fixed system prompt (from model card)
MUSE_SYSTEM = """You're a masterful storyteller and gamemaster. Write in second person present tense (You are), crafting vivid, engaging narratives with authority and confidence."""
