import json
import os
import yaml
from datetime import datetime

from dotenv import load_dotenv

from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import AzureOpenAIModel

from langfuse import Langfuse

from azure_openai_client import invoke_model

load_dotenv()

# =====================================================
# Config
# =====================================================

target_model = os.getenv("TARGET_MODEL")

with open("config/thresholds.yaml", "r") as f:
    thresholds = yaml.safe_load(f)

answer_relevancy_threshold = thresholds["answer_relevancy"]["threshold"]

# =====================================================
# Langfuse
# =====================================================

langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

session_id = f"devops-eval-{datetime.now().strftime('%Y%m%d')}"

user_id = "deepeval-platform"

# =====================================================
# Judge Model
# =====================================================

judge_model = AzureOpenAIModel(
    model=os.getenv("JUDGE_MODEL"),
    deployment_name=os.getenv("JUDGE_MODEL"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version="2024-10-21"
)

metric = AnswerRelevancyMetric(
    threshold=answer_relevancy_threshold,
    model=judge_model
)

# =====================================================
# Evaluation Loop
# =====================================================

with open("datasets/devops_eval.jsonl", "r") as f:

    for line in f:

        test_case_data = json.loads(line)

        question = test_case_data["input"]

        # --------------------------------------------
        # Target Model
        # --------------------------------------------

        answer = invoke_model(
            question,
            target_model
        )

        # --------------------------------------------
        # DeepEval
        # --------------------------------------------

        test_case = LLMTestCase(
            input=question,
            actual_output=answer
        )

        metric.measure(test_case)

        status = (
            "PASS"
            if metric.score >= answer_relevancy_threshold
            else "FAIL"
        )

        # --------------------------------------------
        # Langfuse Trace
        # --------------------------------------------

        trace = langfuse.start_observation(
            name="answer-relevancy-evaluation"
        )

        trace.update(
            input=question,
            output=answer,
            metadata={
                "target_model": target_model,
                "judge_model": os.getenv("JUDGE_MODEL"),
                "metric": "answer_relevancy",
                "threshold": answer_relevancy_threshold,
                "status": status,
                "session_id": session_id,
                "user_id": user_id
            }
        )

        trace.score(
            name="answer_relevancy",
            value=float(metric.score)
        )

        trace.end()

        # --------------------------------------------
        # Console Output
        # --------------------------------------------

        print("\n" + "=" * 80)
        print(f"QUESTION : {question}")
        print(f"TARGET   : {target_model}")
        print(f"SCORE    : {metric.score:.2f}")
        print(f"THRESHOLD: {answer_relevancy_threshold}")
        print(f"STATUS   : {status}")
        print(f"TRACE ID : {trace.trace_id}")
        print(f"REASON   : {metric.reason}")

langfuse.flush()
