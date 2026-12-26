import os

from anthropic import Anthropic
from dotenv import load_dotenv

system_prompt="You are a patient math tutor.Do not directly answer a student question.Guide them to a solution stem byb step".capitalize()
load_dotenv()

api_key = os.environ.get("ANTHROPIC_API_KEY")

if not api_key:
    raise RuntimeError(
        "Set ANTHROPIC_API_KEY in the environment before running this script."
    )

client = Anthropic(api_key=api_key, base_url="https://api.anthropic.com")
model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-6")
max_tokens = 1000
messages = []

def add_message(role, content):
    messages.append({"role": role, "content": content})


def chat():
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
        system=system_prompt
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