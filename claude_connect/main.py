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


def run_claude():
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": "What is the difference between centrifugal juicer and cold press juicer?",
            }
        ],
    )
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
    # response = client.messages.create(
    #     model=model,
    #     max_tokens=max_tokens,
    #     messages=[
    #         {
    #             "role":"user",
    #             "content":"Which are top brands of Cold Press Juicer?"
    #         }
    #     ]
    # )
    for block in response.content:
        if block.type == "text":
            print(block.text)


if __name__ == "__main__":
    try:
        run_claude()
    except AuthenticationError:
        raise SystemExit(
            "Authentication failed (HTTP 401). Set ANTHROPIC_AUTH_TOKEN to a valid "
            "token for the gateway configured in ANTHROPIC_BASE_URL."
        ) from None
