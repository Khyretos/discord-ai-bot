"""_summary_

_extended_summary_

Returns:
    _type_: _description_
"""

import contextlib
import json
import os
import re
import time

import tiktoken
import yaml
from transformers import AutoTokenizer
from yaml.loader import SafeLoader


class ChatLogger:
    """ChatLogger

    example of how messages are parsed and stored

    Returns:
        _type_: _description_
    """

    def num_tokens_from_string(self, string: str) -> int:
        tokenizer = AutoTokenizer.from_pretrained(
            "../oobabooga_windows/text-generation-webui/models/gozfarb_pygmalion-7b-4bit-128g-cuda"
        )

        tokenized_prompt = tokenizer(string, add_special_tokens=True)

        return len(tokenized_prompt["input_ids"])

    def organize_character_context(self, data) -> str:
        """organize_context

        takes the context of the character's file and organizes it

        Args:
            data (_type_): character file

        Returns:
            str: character context
        """
        character_context: str = ""
        with contextlib.suppress(KeyError):
            if f"{data['context']}" != "":
                character_context += f"{data['context']}\n"
        with contextlib.suppress(KeyError):
            if f"{data['char_persona']}" != "":
                character_context += (
                    f"{self.name_ai}'s persona: {data['char_persona']}\n"
                )
        with contextlib.suppress(KeyError):
            if f"{data['mes_example']}" != "":
                character_context += f"Scenario: {data['world_scenario']}\n"
        character_context += f"Scenario:{self.name_user} and {self.name_ai} are having walk through the park\n"
        character_context += "<START>\n"
        # with contextlib.suppress(KeyError):
        #     if f"{data['mes_example']}" != "":
        #         character_context += f"{data['mes_example']}\n"
        # with contextlib.suppress(KeyError):
        #     if f"{data['example_dialogue']}" != "":
        #         character_context += f"{data['example_dialogue']}\n"
        # with contextlib.suppress(KeyError):
        #     if f"{data['char_greeting']}" != "":
        #         character_context += f"{data['char_greeting']}\n"
        # with contextlib.suppress(KeyError):
        #     if f"{data['greeting']}" != "":
        #         character_context += f"{data['greeting']}\n"
        # with contextlib.suppress(KeyError):
        #     if f"{data['first_mes']}" != "":
        #         character_context += f"{self.name_ai}: {data['first_mes']}\n"
        return character_context

    def get_ai_character_context(self) -> str:
        """get_ai_character_context

        This will read a .json file of a character and string together the context

        Args:
            name_user (str): name of the user
            name_ai (str): name of the ai character

        Returns:
            str: context of ai
        """

        file_type = "json"
        filename = f"./Characters/{self.name_ai}.json"

        if not os.path.isfile(filename):
            file_type = "yaml"
            filename = f"./Characters/{self.name_ai}.yaml"

        with open(filename, "r", encoding="utf-8") as file:
            if file_type == "json":
                data = json.load(file)
            elif file_type == "yaml":
                data = yaml.load(file, Loader=SafeLoader)

            character_context: str = self.organize_character_context(data)
            character_context = re.sub("{{(char)}}", self.name_ai, character_context)
            character_context = re.sub("{{(user)}}", self.name_user, character_context)

        return character_context

    def trim_context(self) -> str:
        """trim_context

        Trim the user's message to fit the context.

        Args:
            name_user (str): name of the user
            name_ai (str): name of the ai character

        Returns:
            str: co
        """

        filename = f"./Characters/{self.name_ai}/Chat log/{self.name_user}.json"

        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)

        trimmed_context: str = self.get_ai_character_context()
        total_token_count: int = self.num_tokens_from_string(trimmed_context)
        temp_context = []

        max_new_tokens = 200
        for message_data in reversed(data["chatLog"]):
            if (
                total_token_count + message_data["messageTokenCount"]
                < 2048 - max_new_tokens
            ):
                temp_context.append(message_data["message"])
                total_token_count += message_data["messageTokenCount"]
                continue
            break

        for message_data in reversed(temp_context):
            trimmed_context += f"{message_data}"

        total_token_count = self.num_tokens_from_string(trimmed_context)
        # print(total_token_count)

        if self.is_ai_response:
            return f"{trimmed_context}"
        else:
            return f"{trimmed_context}{self.name_ai}:"

    def create_chat_log_directory(self) -> str:
        """create_chat_log_directory

        creates the necessary files to save the chat log

        Args:
            name_user (str): name of the user
            name_ai (str): name of the ai

        Returns:
            str: filename
        """
        if not os.path.exists("./Characters"):
            os.makedirs("./Characters")

        if not os.path.exists(f"./Characters/{self.name_ai}"):
            os.makedirs(f"./Characters/{self.name_ai}")

        if not os.path.exists(f"./Characters/{self.name_ai}/Images"):
            os.makedirs(f"./Characters/{self.name_ai}/Images")

        if not os.path.exists(f"./Characters/{self.name_ai}/Chat log"):
            os.makedirs(f"./Characters/{self.name_ai}/Chat log")

        filename = f"./Characters/{self.name_ai}/Chat log/{self.name_user}.json"

        if not os.path.isfile(filename):
            with open(f"{filename}", "w", encoding="utf-8") as file:
                empty_chat_log = {
                    "nameAI": self.name_ai,
                    "nameUser": self.name_user,
                    "chatLog": [],
                }
                json.dump(empty_chat_log, file, indent=4)

        return filename

    def write_to_chat_log(self) -> str:
        """write_to_chat_log

        creates the chat log if it does not exists and writes the history of the
        user messages and bot responses

        Args:
            user (string): name of the user that wrote the message
            nameAi (string): name of the AI who the user talked to
            message (string): message user send
        """

        filename = self.create_chat_log_directory()
        message = (
            f"{self.name_ai}:{self.message}"
            if self.is_ai_response
            else f"{self.name_user}: {self.message}\n"
        )

        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            data["chatLog"].append(
                {
                    "message": message,
                    "messageTokenCount": self.num_tokens_from_string(
                        f"{self.name_user}: {self.message}"
                    ),
                    "timestamp": int(time.time()),
                }
            )

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        return self.trim_context()

    def __init__(
        self, name_user: str, name_ai: str, message: str, is_ai_response: bool = False
    ) -> None:
        self.name_user = name_user
        self.name_ai = name_ai
        self.message = message
        self.is_ai_response = is_ai_response

    def __call__(self):
        return self.write_to_chat_log()
