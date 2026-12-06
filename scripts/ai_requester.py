""" _summary_

_extended_summary_

Returns:
    _type_: _description_
"""
import requests

from chat_logger import ChatLogger

HOST = "localhost:5000"
URI = f"http://{HOST}/api/v1/generate"

# logger = ChatLogger()


class AIRequester:
    """_summary_

    _extended_summary_
    """

    def define_stopping_strings(self):
        """define_stopping_strings _summary_

        _extended_summary_
        """
        return [
            f"\n{self.name_user.lower()}",
            f"\n{self.name_user}",
            f"\n{self.name_ai.lower()}",
            f"\n{self.name_ai}",
            "\nYou",
            "\nMe",
        ]

    def filter_response(self, message) -> str:
        """filter_response _summary_

        _extended_summary_

        Args:
            message (_type_): _description_

        Returns:
            _type_: _description_
        """
        for string in self.stopping_strings:
            message = message.removesuffix(string)
        return message

    def send_prompt(self, context):
        """request

        sends the request to the Ooba booga API

        Args:
            context (_type_): context of everything

        Returns:
            _type_: _description_
        """
        body = {
            "prompt": context,
            "max_new_tokens": 85,
            "do_sample": True,
            "temperature": 0.65,
            "top_p": 0.9,
            "typical_p": 1,
            "repetition_penalty": 1.18,
            "top_k": 0,
            "min_length": 0,
            "no_repeat_ngram_size": 0,
            "num_beams": 1,
            "penalty_alpha": 0,
            "length_penalty": 1,
            "early_stopping": False,
            "seed": -1,
            "add_bos_token": True,
            "truncation_length": 2048,
            "ban_eos_token": False,
            "skip_special_tokens": True,
            "stopping_strings": self.stopping_strings,
        }

        return requests.post(URI, json=body, timeout=120)

    def prompt(self) -> str:
        """run _summary_

        _extended_summary_
        """

        context = ChatLogger(
            self.name_user, self.name_ai, self.message, False
        ).write_to_chat_log()

        response = self.send_prompt(context)

        if response.status_code == 200:
            ai_response = response.json()["results"][0]["text"]
            filtered_response = self.filter_response(ai_response) + "\n"
            ChatLogger(
                self.name_user, self.name_ai, filtered_response, True
            ).write_to_chat_log()
            # print(response)
            # print(filtered_response)
            return filtered_response
        return ""

    def __init__(self, name_user: str, name_ai: str, message: str) -> None:
        self.name_user = name_user
        self.name_ai = name_ai
        self.message = message
        self.stopping_strings = self.define_stopping_strings()

    def __call__(self, name_user: str, name_ai: str, message: str) -> str:
        self.name_user = name_user
        self.name_ai = name_ai
        self.message = message
        self.stopping_strings = self.define_stopping_strings()
        return self.prompt()
