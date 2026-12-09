import json
import os
from dotenv import load_dotenv

from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import AzureOpenAIModel

from azure_openai_client import invoke_model

load_dotenv()

target_model = os.getenv("TARGET_MODEL")

judge_model = AzureOpenAIModel(
    model=os.getenv("JUDGE_MODEL"),
    deployment_name=os.getenv("JUDGE_MODEL"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version="2024-10-21"
)

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge_model
)

with open("datasets/devops_eval.jsonl", "r") as f:
    for line in f:
        test_case_data = json.loads(line)

        question = test_case_data["input"]

        answer = invoke_model(
            question,
            target_model
        )

        test_case = LLMTestCase(
            input=question,
            actual_output=answer
        )

        metric.measure(test_case)

        status = "PASS" if metric.score >= 0.7 else "FAIL"

        print("\n" + "=" * 80)
        print(f"QUESTION : {question}")
        print(f"TARGET   : {target_model}")
        print(f"SCORE    : {metric.score:.2f}")
        print(f"STATUS   : {status}")
        print(f"REASON   : {metric.reason}")
