import os
from getpass import getpass

from openai import OpenAI


ORIGINAL_MODEL = "gemini-3.5-flash-lite"

BASE_URL = (
    "https://generativelanguage.googleapis.com/"
    "v1beta/openai/"
)

api_key = (
    os.environ.get("GEMINI_API_KEY")
    or getpass("Enter Gemini API key: ")
)

client = OpenAI(
    api_key=api_key,
    base_url=BASE_URL,
    timeout=120.0,
    max_retries=0
)

print("\nAVAILABLE GEMINI MODELS")
print("=" * 80)

models = client.models.list()

model_ids = sorted({
    model.id
    for model in models
    if "gemini" in model.id.lower()
})

for model_id in model_ids:

    if ORIGINAL_MODEL == model_id.split("/")[-1]:

        print(
            model_id,
            "[Original prediction model]"
        )

    else:

        print(model_id)

print("\nTotal Gemini models:", len(model_ids))

print("\nPASS: Gemini API connection verified.")