import os

from anthropic import Anthropic, AuthenticationError
from dotenv import load_dotenv

load_dotenv()

auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
base_url = os.environ.get("ANTHROPIC_BASE_URL")
if not auth_token or not base_url:
    raise RuntimeError(
        "Set ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL in the environment "
        "before running this script."
    )

client = Anthropic(auth_token=auth_token, base_url=base_url)
model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
max_tokens = 1000
def add_user_message(messages,text):
    user_message={"role":"user","content":text}
    messages.append(user_message)

def add_assistant_message(messages,text):
    assistant_message={"role":"assistant","content":text}
    messages.append(assistant_message)

def chat(messages):
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
    )
    # Invalid way of multiturn conversation
    # response = client.messages.create(
    #     model=model,
    #     max_tokens=max_tokens,
    #     messages=[
    #         {
    #             "role": "user",
    #             "content": "Write another sentence?"
    #         }
    #     ],
    # )
    print(messages)
    for block in message.content:
        if block.type == "text":
            return block.text


if __name__ == "__main__":
    messages =[]
    try:
        add_user_message(messages, "What is the difference between cold press and centrifugal juicer?")
        response=chat(messages)
        add_assistant_message(messages,response)
        add_user_message(messages,"How are Dylect nutrimax and nutripro juicers compare them?")
        response=chat(messages)
        print(response)
    except AuthenticationError:
        raise SystemExit(
            "Authentication failed (HTTP 401). Set ANTHROPIC_AUTH_TOKEN to a valid "
            "token for the gateway configured in ANTHROPIC_BASE_URL."
        ) from None
