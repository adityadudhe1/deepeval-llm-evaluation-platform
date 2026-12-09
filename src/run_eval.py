mport json
import os
from dotenv import load_dotenv
from azure_openai_client import invoke_model

load_dotenv()

target_model = os.getenv("TARGET_MODEL")

with open("datasets/devops_eval.jsonl", "r") as f:
    for line in f:
        test_case = json.loads(line)

        question = test_case["input"]

        response = invoke_model(
            question,
            target_model
        )

        print("\n" + "=" * 60)
        print(f"MODEL: {target_model}")
        print(f"QUESTION: {question}")
        print(f"RESPONSE: {response}")
