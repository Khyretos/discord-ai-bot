import json
import logging
import os

import gradio as gr
import prompts as default_prompts
from conversation_store import ConversationStore

# Determine script directory for absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "databases", "conversations.db")

# Ensure directory exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("settings_ui")

store = ConversationStore(db_path=DB_PATH)

# ==================== Parameter Definitions ====================
PARAM_SPECS = [
    {
        "name": "temperature",
        "label": "Temperature",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 0.7,
        "step": 0.01,
    },
    {
        "name": "top_p",
        "label": "Top P",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.9,
        "step": 0.01,
    },
    {
        "name": "top_k",
        "label": "Top K",
        "type": "slider",
        "min": 0,
        "max": 100,
        "default": 40,
        "step": 1,
    },
    {
        "name": "top_a",
        "label": "Top A",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.0,
        "step": 0.01,
    },
    {
        "name": "tfs",
        "label": "TFS",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 1.0,
        "step": 0.01,
    },
    {
        "name": "typical_p",
        "label": "Typical P",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 1.0,
        "step": 0.01,
    },
    {
        "name": "min_p",
        "label": "Min P",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.05,
        "step": 0.01,
    },
    {
        "name": "epsilon_cutoff",
        "label": "Epsilon Cutoff",
        "type": "slider",
        "min": 0,
        "max": 10,
        "default": 0,
        "step": 0.1,
    },
    {
        "name": "eta_cutoff",
        "label": "Eta Cutoff",
        "type": "slider",
        "min": 0,
        "max": 10,
        "default": 0,
        "step": 0.1,
    },
    {
        "name": "repetition_penalty",
        "label": "Repetition Penalty",
        "type": "slider",
        "min": 1.0,
        "max": 2.0,
        "default": 1.0,
        "step": 0.01,
    },
    {
        "name": "frequency_penalty",
        "label": "Frequency Penalty",
        "type": "slider",
        "min": -2.0,
        "max": 2.0,
        "default": 0.0,
        "step": 0.01,
    },
    {
        "name": "presence_penalty",
        "label": "Presence Penalty",
        "type": "slider",
        "min": -2.0,
        "max": 2.0,
        "default": 0.0,
        "step": 0.01,
    },
    {
        "name": "encoder_repetition_penalty",
        "label": "Encoder Repetition Penalty",
        "type": "slider",
        "min": 1.0,
        "max": 2.0,
        "default": 1.0,
        "step": 0.01,
    },
    {
        "name": "no_repeat_ngram_size",
        "label": "No Repeat Ngram Size",
        "type": "slider",
        "min": 0,
        "max": 10,
        "default": 0,
        "step": 1,
    },
    {
        "name": "mirostat_mode",
        "label": "Mirostat Mode",
        "type": "slider",
        "min": 0,
        "max": 2,
        "default": 0,
        "step": 1,
    },
    {
        "name": "mirostat_tau",
        "label": "Mirostat Tau",
        "type": "slider",
        "min": 0.0,
        "max": 10.0,
        "default": 5.0,
        "step": 0.1,
    },
    {
        "name": "mirostat_eta",
        "label": "Mirostat Eta",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.1,
        "step": 0.01,
    },
    {
        "name": "dry_multiplier",
        "label": "DRY Multiplier",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 0.9,
        "step": 0.01,
    },
    {
        "name": "dry_base",
        "label": "DRY Base",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 1.75,
        "step": 0.01,
    },
    {
        "name": "dry_allowed_length",
        "label": "DRY Allowed Length",
        "type": "slider",
        "min": 0,
        "max": 10,
        "default": 2,
        "step": 1,
    },
    {
        "name": "dry_penalty_last_n",
        "label": "DRY Penalty Last N",
        "type": "slider",
        "min": 0,
        "max": 4096,
        "default": 4,
        "step": 1,
    },
    {
        "name": "xtc_probability",
        "label": "XTC Probability",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.0,
        "step": 0.01,
    },
    {
        "name": "xtc_threshold",
        "label": "XTC Threshold",
        "type": "slider",
        "min": 0.0,
        "max": 1.0,
        "default": 0.1,
        "step": 0.01,
    },
    {
        "name": "max_tokens",
        "label": "Max Tokens",
        "type": "slider",
        "min": 1,
        "max": 4096,
        "default": 300,
        "step": 1,
    },
    {
        "name": "min_length",
        "label": "Min Length",
        "type": "slider",
        "min": 0,
        "max": 500,
        "default": 0,
        "step": 1,
    },
    {
        "name": "dynatemp",
        "label": "Dynamic Temperature",
        "type": "checkbox",
        "default": False,
    },
    {
        "name": "min_temp",
        "label": "Min Temperature",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 0.0,
        "step": 0.01,
    },
    {
        "name": "max_temp",
        "label": "Max Temperature",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 2.0,
        "step": 0.01,
    },
    {
        "name": "dynatemp_exponent",
        "label": "Dynamic Temp Exponent",
        "type": "slider",
        "min": 0.0,
        "max": 2.0,
        "default": 1.0,
        "step": 0.01,
    },
    {
        "name": "grammar_string",
        "label": "Grammar String",
        "type": "text",
        "default": "",
    },
    {
        "name": "json_schema",
        "label": "JSON Schema (as JSON)",
        "type": "text",
        "default": "{}",
    },
    {"name": "do_sample", "label": "Do Sample", "type": "checkbox", "default": True},
    {
        "name": "early_stopping",
        "label": "Early Stopping",
        "type": "checkbox",
        "default": False,
    },
    {
        "name": "add_bos_token",
        "label": "Add BOS Token",
        "type": "checkbox",
        "default": True,
    },
    {
        "name": "ban_eos_token",
        "label": "Ban EOS Token",
        "type": "checkbox",
        "default": False,
    },
    {
        "name": "skip_special_tokens",
        "label": "Skip Special Tokens",
        "type": "checkbox",
        "default": True,
    },
]

# ==================== Prompt Information ====================
PROMPT_INFO = {
    "NARRATOR_SUMMARY": {
        "description": "Narrator summary of user message (used only in roleplay threads).",
        "placeholders": ["{user_message}", "{user_name}"],
    },
    "SITUATION_SUMMARY": {
        "description": "Summary of the last exchange (roleplay only). Updated after each AI response.",
        "placeholders": ["{user_message}", "{ai_response}"],
    },
    "LOCATION_EXTRACTION": {
        "description": "Extract location name from text, using recent conversation context.",
        "placeholders": ["{conversation_context}", "{text}"],
    },
    "CHARACTER_NAME_INFERENCE": {
        "description": "Infer character name from the full character JSON data.",
        "placeholders": ["{char_data}"],
    },
    "LOCATION_FROM_CHARACTER": {
        "description": "Infer default location from character JSON data.",
        "placeholders": ["{char_data}"],
    },
    "SCENE_SUMMARY": {
        "description": "Initial scene summary when a roleplay thread is created.",
        "placeholders": [
            "{name}",
            "{personality}",
            "{scenario}",
            "{location}",
            "{starter_message}",
        ],
    },
    "SELF_REVIEW": {
        "description": "Self‑review of AI response (enforces formatting and prevents repetition).",
        "placeholders": ["{char_name}", "{context}", "{raw_text}", "{user_name}"],
    },
    "DOCUMENT_SUMMARY": {
        "description": "Summarize attached documents in a question thread.",
        "placeholders": ["{file_descriptions}"],
    },
    "RESPONSE_FORMATTER": {
        "description": "Format non‑roleplay responses into a Discord embed (JSON output).",
        "placeholders": ["{original_text}"],
    },
    "ROLEPLAY_PARSER": {
        "description": "Parse a roleplay response into action/dialogue segments (JSON output).",
        "placeholders": ["{main_character}", "{context}", "{raw_text}"],
    },
}

# ==================== Helper Functions ====================


def load_thread_choices():
    threads = store.get_all_threads()
    return [
        (f"[{t['tag']}] {t['name']} (ID: {t['id']})", str(t["id"])) for t in threads
    ]


def get_thread_tag(thread_id):
    return store.get_thread_tag(thread_id)


def update_form(thread_id_str):
    if not thread_id_str:
        return [spec["default"] for spec in PARAM_SPECS]
    thread_id = int(thread_id_str)
    tag = store.get_thread_tag(thread_id)
    if not tag:
        return [spec["default"] for spec in PARAM_SPECS]
    params = store.get_effective_params(thread_id, tag)
    values = []
    for spec in PARAM_SPECS:
        val = params.get(spec["name"], spec["default"])
        if spec["type"] == "checkbox":
            val = bool(val)
        values.append(val)
    return values


def save_thread_params(thread_id_str, *values):
    if not thread_id_str:
        defaults = [spec["default"] for spec in PARAM_SPECS]
        return defaults + ["No thread selected"]
    thread_id = int(thread_id_str)
    params = {spec["name"]: val for spec, val in zip(PARAM_SPECS, values)}
    store.set_generation_params("thread", thread_id, params)
    logger.info(f"Thread settings saved for thread {thread_id}")
    return list(values) + [f"Settings saved for thread {thread_id}"]


def load_topic_params(tag):
    if not tag:
        return [spec["default"] for spec in PARAM_SPECS]
    params = store.get_generation_params("topic", tag) or {}
    values = []
    for spec in PARAM_SPECS:
        val = params.get(spec["name"], spec["default"])
        if spec["type"] == "checkbox":
            val = bool(val)
        values.append(val)
    return values


def save_topic_params(tag, *values):
    if not tag:
        defaults = [spec["default"] for spec in PARAM_SPECS]
        return defaults + ["No topic selected"]
    params = {spec["name"]: val for spec, val in zip(PARAM_SPECS, values)}
    store.set_generation_params("topic", tag, params)
    logger.info(f"Topic settings saved for '{tag}'")
    return list(values) + [f"Settings saved for topic '{tag}'"]


def load_global_params():
    params = store.get_generation_params("global") or {}
    values = []
    for spec in PARAM_SPECS:
        val = params.get(spec["name"], spec["default"])
        if spec["type"] == "checkbox":
            val = bool(val)
        values.append(val)
    return values


def save_global_params(*values):
    params = {spec["name"]: val for spec, val in zip(PARAM_SPECS, values)}
    store.set_generation_params("global", None, params)
    logger.info("Global settings saved")
    return list(values) + ["Global settings saved"]


def load_conversation(thread_id_str):
    if not thread_id_str:
        return []
    thread_id = int(thread_id_str)
    messages = store.get_messages_with_ids(thread_id)
    data = [[msg["id"], msg["role"], msg["content"], False] for msg in messages]
    return data


def add_message(thread_id_str, role, content):
    if not thread_id_str or not content:
        return [], "Please select a thread and enter content."
    thread_id = int(thread_id_str)
    import time

    store.add_message(thread_id, role, content, tokens=0, timestamp=int(time.time()))
    new_data = load_conversation(thread_id_str)
    return new_data, "Message added."


def save_conversation(thread_id_str, df_data):
    if not thread_id_str:
        return "No thread selected."
    thread_id = int(thread_id_str)
    changes = 0
    for row in df_data:
        msg_id = int(row[0])
        role = row[1]
        content = row[2]
        delete = row[3]

        if delete:
            if msg_id > 0:
                store.delete_message(msg_id)
                changes += 1
        else:
            if msg_id > 0:
                store.update_message(msg_id, role, content)
                changes += 1
    if changes:
        return f"Conversation updated ({changes} changes)."
    else:
        return "No changes detected."


# ==================== Prompt Functions ====================


def get_prompt_names():
    return [name for name in dir(default_prompts) if name.isupper()]


def load_prompt(name):
    stored = store.get_prompt(name)
    default = getattr(default_prompts, name, "")
    text = stored if stored is not None else default
    info = PROMPT_INFO.get(name, {"description": "", "placeholders": []})
    info_text = (
        f"**Description:** {info['description']}\n\n**Available placeholders:**\n"
    )
    if info["placeholders"]:
        info_text += "\n".join(f"- `{p}`" for p in info["placeholders"])
    else:
        info_text += "None"
    return text, info_text


def save_prompt(name, text):
    store.set_prompt(name, text)
    return f"Prompt '{name}' saved."


def reset_prompt(name):
    default = getattr(default_prompts, name, "")
    store.set_prompt(name, default)
    return default, f"Prompt '{name}' reset to default."


# ==================== Build UI ====================

with gr.Blocks(title="Generation Settings") as demo:
    gr.Markdown("# 🎛️ Model Generation Settings")
    gr.Markdown("Hierarchy: **Thread > Topic > Global**. Changes apply immediately.")

    with gr.Tabs():
        # ========== Thread Settings Tab ==========
        with gr.TabItem("Thread Settings"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        thread_selector = gr.Dropdown(
                            choices=[], label="Select Thread", interactive=True
                        )
                        refresh_btn = gr.Button("🔄 Refresh")
                    thread_params = []
                    with gr.Group():
                        for spec in PARAM_SPECS:
                            if spec["type"] == "slider":
                                control = gr.Slider(
                                    label=spec["label"],
                                    minimum=spec["min"],
                                    maximum=spec["max"],
                                    step=spec["step"],
                                    value=spec["default"],
                                )
                            elif spec["type"] == "checkbox":
                                control = gr.Checkbox(
                                    label=spec["label"], value=spec["default"]
                                )
                            elif spec["type"] == "text":
                                control = gr.Textbox(
                                    label=spec["label"], value=spec["default"]
                                )
                            thread_params.append(control)
                    save_thread_btn = gr.Button("💾 Save Thread Settings")
                    thread_status = gr.Textbox(label="Status", interactive=False)

                with gr.Column(scale=1):
                    gr.Markdown("### Conversation History")
                    conv_df = gr.DataFrame(
                        headers=["ID", "Role", "Content", "Delete"],
                        datatype=["number", "str", "str", "bool"],
                        row_count=10,
                        interactive=True,
                        label="Messages (edit, mark for deletion)",
                    )
                    with gr.Row():
                        add_role = gr.Dropdown(
                            choices=["user", "assistant", "system"],
                            value="user",
                            label="Role",
                        )
                        add_content = gr.Textbox(
                            label="Content", placeholder="New message text"
                        )
                        add_btn = gr.Button("➕ Add")
                    save_convo_btn = gr.Button("💾 Save Conversation Changes")
                    convo_status = gr.Textbox(label="Status", interactive=False)

            # Events
            def update_thread_choices():
                return gr.update(choices=load_thread_choices())

            demo.load(fn=update_thread_choices, outputs=thread_selector)

            thread_selector.change(
                fn=update_form, inputs=[thread_selector], outputs=thread_params
            ).then(fn=load_conversation, inputs=[thread_selector], outputs=[conv_df])

            refresh_btn.click(fn=update_thread_choices, outputs=thread_selector)

            save_thread_btn.click(
                fn=save_thread_params,
                inputs=[thread_selector] + thread_params,
                outputs=thread_params + [thread_status],
            )

            add_btn.click(
                fn=add_message,
                inputs=[thread_selector, add_role, add_content],
                outputs=[conv_df, convo_status],
            )

            save_convo_btn.click(
                fn=save_conversation,
                inputs=[thread_selector, conv_df],
                outputs=[convo_status],
            )

        # ========== Topic Settings Tab ==========
        with gr.TabItem("Topic Settings"):
            topic_selector = gr.Dropdown(
                choices=[], label="Select Topic", interactive=True
            )
            topic_params = []
            with gr.Group():
                for spec in PARAM_SPECS:
                    if spec["type"] == "slider":
                        control = gr.Slider(
                            label=spec["label"],
                            minimum=spec["min"],
                            maximum=spec["max"],
                            step=spec["step"],
                            value=spec["default"],
                        )
                    elif spec["type"] == "checkbox":
                        control = gr.Checkbox(
                            label=spec["label"], value=spec["default"]
                        )
                    elif spec["type"] == "text":
                        control = gr.Textbox(label=spec["label"], value=spec["default"])
                    topic_params.append(control)
            save_topic_btn = gr.Button("💾 Save Topic Settings")
            topic_status = gr.Textbox(label="Status", interactive=False)

            def update_topic_choices():
                # Default topics that should always appear
                default_topics = ["roleplay", "conversation", "question"]
                # Get any additional tags from existing threads
                thread_tags = set(t["tag"] for t in store.get_all_threads())
                # Combine and sort
                all_tags = sorted(set(default_topics) | thread_tags)
                return gr.update(choices=all_tags)

                tags = list(set(t["tag"] for t in store.get_all_threads()))
                return gr.update(choices=tags)

            demo.load(fn=update_topic_choices, outputs=topic_selector)

            topic_selector.change(
                fn=load_topic_params, inputs=[topic_selector], outputs=topic_params
            )
            save_topic_btn.click(
                fn=save_topic_params,
                inputs=[topic_selector] + topic_params,
                outputs=topic_params + [topic_status],
            )

        # ========== Global Settings Tab ==========
        with gr.TabItem("Global Settings"):
            global_params = []
            with gr.Group():
                for spec in PARAM_SPECS:
                    if spec["type"] == "slider":
                        control = gr.Slider(
                            label=spec["label"],
                            minimum=spec["min"],
                            maximum=spec["max"],
                            step=spec["step"],
                            value=spec["default"],
                        )
                    elif spec["type"] == "checkbox":
                        control = gr.Checkbox(
                            label=spec["label"], value=spec["default"]
                        )
                    elif spec["type"] == "text":
                        control = gr.Textbox(label=spec["label"], value=spec["default"])
                    global_params.append(control)
            save_global_btn = gr.Button("💾 Save Global Settings")
            global_status = gr.Textbox(label="Status", interactive=False)

            demo.load(fn=load_global_params, outputs=global_params)
            save_global_btn.click(
                fn=save_global_params,
                inputs=global_params,
                outputs=global_params + [global_status],
            )

        # ========== Prompt Templates Tab ==========
        with gr.TabItem("Prompt Templates"):
            gr.Markdown(
                "Edit the prompts used by the bot. Placeholders like `{user_message}` will be replaced dynamically."
            )
            prompt_names = get_prompt_names()
            with gr.Row():
                prompt_selector = gr.Dropdown(
                    choices=prompt_names, label="Select Prompt", interactive=True
                )
            prompt_info_md = gr.Markdown("")
            prompt_text = gr.Textbox(label="Prompt Text", lines=20, max_lines=30)
            with gr.Row():
                save_prompt_btn = gr.Button("💾 Save Prompt")
                reset_prompt_btn = gr.Button("↩️ Reset to Default")
            prompt_status = gr.Textbox(label="Status", interactive=False)

            prompt_selector.change(
                fn=load_prompt,
                inputs=[prompt_selector],
                outputs=[prompt_text, prompt_info_md],
            )
            save_prompt_btn.click(
                fn=save_prompt,
                inputs=[prompt_selector, prompt_text],
                outputs=[prompt_status],
            )
            reset_prompt_btn.click(
                fn=reset_prompt,
                inputs=[prompt_selector],
                outputs=[prompt_text, prompt_status],
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, theme=gr.themes.Soft())
