
import os
import json
import time

from pathlib import Path

from dotenv import load_dotenv

from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    APIStatusError
)


PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env")


def main():

    print("=" * 65)
    print("STIGMERGIC-XRAG GEMINI CONNECTIVITY TEST")
    print("=" * 65)

    api_key = os.getenv("GEMINI_API_KEY")

    base_url = os.getenv(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    model = os.getenv(
        "LLM_MODEL",
        "gemini-3.5-flash-lite"
    )

    timeout = float(
        os.getenv("LLM_TIMEOUT", "60")
    )

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is missing."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=0
    )

    print("\nModel:", model)
    print("API key configured: True")
    print("Automatic retries: Disabled")

    started = time.perf_counter()

    try:

        response = client.chat.completions.create(

            model=model,

            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return only a valid JSON object."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        'Return {"status":"ok",'
                        '"message":"Gemini is ready"}'
                    )
                }
            ],

            temperature=0,

            max_tokens=256,

            response_format={
                "type": "json_object"
            }
        )

        elapsed = time.perf_counter() - started

        choice = response.choices[0]

        content = choice.message.content

        print("\nRaw response:")

        print(content)

        if choice.finish_reason != "stop":

            raise RuntimeError(
                f"Unexpected finish reason: "
                f"{choice.finish_reason}"
            )

        if not content:

            raise RuntimeError(
                "Empty API response."
            )

        parsed = json.loads(content)

        if not isinstance(parsed, dict):

            raise RuntimeError(
                "Expected a JSON object."
            )

        if parsed.get("status") != "ok":

            raise RuntimeError(
                "Unexpected connectivity response."
            )

        print("\nParsed response:")

        print(
            json.dumps(
                parsed,
                indent=4
            )
        )

        print(
            "\nResponse model:",
            response.model
        )

        print(
            "Finish reason:",
            choice.finish_reason
        )

        if response.usage:

            print(
                "Input tokens:",
                response.usage.prompt_tokens
            )

            print(
                "Output tokens:",
                response.usage.completion_tokens
            )

            print(
                "Total tokens:",
                response.usage.total_tokens
            )

        print(
            f"Response time: {elapsed:.2f} seconds"
        )

        print("\nAPI requests: 1")

        print(
            "PASS: GEMINI CONNECTIVITY VERIFIED"
        )

    except AuthenticationError:

        print(
            "\nFAIL: API authentication failed."
        )

        print(
            "Check your Gemini API key."
        )

        raise SystemExit(1)

    except RateLimitError:

        print(
            "\nFAIL: API rate limit or quota exceeded."
        )

        print(
            "Check your free-tier project quota."
        )

        raise SystemExit(1)

    except APITimeoutError:

        print(
            "\nFAIL: API request timed out."
        )

        raise SystemExit(1)

    except APIConnectionError:

        print(
            "\nFAIL: Could not connect to Gemini."
        )

        raise SystemExit(1)

    except APIStatusError as error:

        print(
            "\nFAIL: API status error:",
            error.status_code
        )

        raise SystemExit(1)

    except (ValueError, RuntimeError) as error:

        print(
            "\nFAIL: Response validation:",
            str(error)
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()
