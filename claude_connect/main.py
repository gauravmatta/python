import os

from anthropic import Anthropic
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
    print(response.content[0].text)


if __name__ == "__main__":
    run_claude()
