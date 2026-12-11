import json
import os
import yaml
from datetime import datetime

from dotenv import load_dotenv

from deepeval.test_case import LLMTestCase
from deepeval.models import AzureOpenAIModel
from deepeval.metrics import (
    AnswerRelevancyMetric,
)

from langfuse import Langfuse

from azure_openai_client import invoke_model

# =====================================================
# Load Configuration
# =====================================================

load_dotenv()

target_model = os.getenv("TARGET_MODEL")

with open("config/thresholds.yaml", "r") as f:
    thresholds = yaml.safe_load(f)

# =====================================================
# Langfuse
# =====================================================

langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

session_id = f"devops-eval-{datetime.now().strftime('%Y%m%d%H%M')}"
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

# =====================================================
# Metric Registry
#
# Add new metrics here only
# =====================================================

metrics = {
    "answer_relevancy": AnswerRelevancyMetric(
        threshold=thresholds["answer_relevancy"]["threshold"],
        model=judge_model
    )
}

# =====================================================
# Evaluation Loop
# =====================================================

with open("datasets/devops_eval.jsonl", "r") as f:

    for line in f:

        test_case_data = json.loads(line)

        question = test_case_data["input"]
        expected_output = test_case_data["expected_output"]

        # -------------------------------------------------
        # Target Model Response
        # -------------------------------------------------

        answer = invoke_model(
            question,
            target_model
        )

        # -------------------------------------------------
        # DeepEval Test Case
        # -------------------------------------------------

        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=expected_output
        )

        # -------------------------------------------------
        # Run Metrics
        # -------------------------------------------------

        results = {}

        for metric_name, metric in metrics.items():

            metric.measure(test_case)

            results[metric_name] = {
                "score": metric.score,
                "reason": metric.reason,
                "threshold": metric.threshold
            }

        # -------------------------------------------------
        # Overall Pass/Fail
        # -------------------------------------------------

        overall_pass = all(
            result["score"] >= result["threshold"]
            for result in results.values()
        )

        status = "PASS" if overall_pass else "FAIL"

        # -------------------------------------------------
        # Langfuse Trace
        # -------------------------------------------------

        trace = langfuse.start_observation(
            name="model-upgrade-evaluation"
        )

        trace.update(
            input=question,
            output=answer,
            metadata={
                "target_model": target_model,
                "judge_model": os.getenv("JUDGE_MODEL"),
                "status": status,
                "session_id": session_id,
                "user_id": user_id,
                "metrics": list(results.keys())
            }
        )

        for metric_name, result in results.items():

            trace.score(
                name=metric_name,
                value=float(result["score"])
            )

        trace.end()

        # -------------------------------------------------
        # Console Output
        # -------------------------------------------------

        print("\n" + "=" * 100)
        print(f"QUESTION : {question}")
        print(f"TARGET MODEL : {target_model}")
        print(f"STATUS : {status}")
        print(f"TRACE ID : {trace.trace_id}")

        for metric_name, result in results.items():

            print(
                f"{metric_name.upper():20} "
                f"Score={result['score']:.2f} "
                f"Threshold={result['threshold']:.2f}"
            )

            print(
                f"{metric_name.upper()} REASON:"
            )

            print(
                result["reason"]
            )

            print()

# =====================================================
# Flush Langfuse
# =====================================================

langfuse.flush()
