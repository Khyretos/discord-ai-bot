from ai_requester import AIRequester


def start_discusion(participant_1: str, participant_2: str, first_message: str):
    for test in range(30):
        if test == 0:
            print(f"{test}- {participant_1}: {first_message}")
            message = AIRequester(participant_1, participant_2, first_message).prompt()
        else:
            message = AIRequester(participant_1, participant_2, message).prompt()
        print(f"{test}- {participant_2}:{message}")
        message = message.removeprefix(f"{participant_2}: ")
        message = message.removesuffix("\n")
        message = AIRequester(participant_2, participant_1, message).prompt()
        print(f"{test}- {participant_1}:{message}")


start_discusion(
    "Guts",
    "Grifith",
    "Hey there how was your day?",
)
