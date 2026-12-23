import os
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
base_url = os.environ.get("ANTHROPIC_BASE_URL")
messages = []

if not auth_token or not base_url:
    raise RuntimeError(
        "Set ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL in the environment "
        "before running this script."
    )

client = Anthropic(auth_token=auth_token, base_url=base_url)
model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
max_tokens = 1000


def add_message(role, content):
    messages.append({"role": role, "content": content})


def chat():
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
    )
    text = "".join(block.text for block in message.content if block.type == "text")
    add_message("assistant", text)
    return text


if __name__ == "__main__":
    while True:
        user_input = input(">")
        add_message("user", user_input)
        response = chat()
        print(messages)
        print("-------")
        print(response)
        print("-------")
