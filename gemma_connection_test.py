from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from study_matcher.agent import create_chat_model  # noqa: E402
from study_matcher.config import load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the chair's OpenAI-compatible Gemma server through LangChain."
    )
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: Gemma connection successful",
    )
    parser.add_argument(
        "--conversation",
        action="store_true",
        help="Run a two-turn conversation to verify message-history handling.",
    )
    parser.add_argument("--config", default="matcher.toml")
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(ROOT / args.config)
    config = replace(
        config,
        agent=replace(
            config.agent,
            timeout_seconds=args.timeout,
            max_retries=0,
        ),
    )
    model = create_chat_model(config)
    try:
        if args.conversation:
            messages = [
                SystemMessage(content="Answer briefly and follow the user's instructions."),
                HumanMessage(content="Remember that my project code is ORCHID. Reply only: Noted."),
            ]
            first_response = model.invoke(messages)
            response = model.invoke(
                [
                    *messages,
                    first_response,
                    HumanMessage(content="What is my project code? Reply with only the code."),
                ]
            )
        else:
            first_response = None
            response = model.invoke(args.prompt)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            str(item.get("text") or item)
            if isinstance(item, dict)
            else str(item)
            for item in content
        )
    content_text = str(content).strip()
    if not content_text:
        print("ERROR: The server returned an empty response.")
        return 1

    print(f"Connected to {config.agent.model} via LangChain.")
    if first_response is not None:
        print(f"Assistant turn 1: {str(first_response.content).strip()}")
        print(f"Assistant turn 2: {content_text}")
        return 0
    print(content_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
