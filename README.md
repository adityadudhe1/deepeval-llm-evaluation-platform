# DeepEval LLM Evaluation Platform

## Overview

DeepEval LLM Evaluation Platform is a quality validation framework for Large Language Models (LLMs) built using DeepEval, Azure OpenAI, and Langfuse.

The platform automates model quality assessment by evaluating responses against predefined datasets and configurable quality thresholds before production deployment. It supports model upgrade validation, prompt regression testing, and RAG evaluation use cases commonly found in enterprise AI platforms.

---

## Objective

Validate LLM response quality before production deployment by implementing automated evaluation, scoring, and observability.

The platform helps answer:

- Is the new model better than the current production model?
- Did a prompt change improve or degrade response quality?
- Did a RAG retrieval configuration change improve answer quality?
- Are responses meeting predefined quality thresholds?

---

## Architecture

```text
Dataset
   │
   ▼
GPT-4.1-nano (Target Model)
   │
   ▼
Generated Response
   │
   ▼
DeepEval
   │
   ▼
GPT-4.1-mini (LLM Judge)
   │
   ▼
Quality Score
   │
   ▼
PASS / FAIL
   │
   ▼
Langfuse Observability
```

---

## Components

### Target Model

```text
Azure OpenAI GPT-4.1-nano
```

Responsible for generating responses to evaluation questions.

### Judge Model

```text
Azure OpenAI GPT-4.1-mini
```

Acts as the LLM-as-a-Judge model used by DeepEval to score responses.

### DeepEval

Used to perform automated LLM quality evaluation and regression testing.

### Langfuse

Provides observability for evaluation runs, traces, scores, metadata, and evaluation results.

---

## Evaluation Flow

```text
Question
   │
   ▼
Target Model (GPT-4.1-nano)
   │
   ▼
Answer
   │
   ▼
DeepEval
   │
   ▼
Judge Model (GPT-4.1-mini)
   │
   ▼
Quality Metrics
   │
   ▼
PASS / FAIL
   │
   ▼
Langfuse Trace
```

---

## Metrics

### Answer Relevancy

Measures whether the generated response answers the user's question.

Example:

```text
Question:
What is Kubernetes?

Answer:
Kubernetes is an open-source container orchestration platform.
```

Result:

```text
High Relevancy Score
```

### Faithfulness

Measures whether the generated response is grounded in retrieved RAG context.

### Hallucination

Measures whether the response contains unsupported or fabricated information when compared against provided context.

---

## Quality Thresholds

Configured externally through:

```text
config/thresholds.yaml
```

Current thresholds:

```yaml
answer_relevancy:
  threshold: 0.80

faithfulness:
  threshold: 0.85

hallucination:
  threshold: 0.90
```

This enables quality gates without changing application code.

---

## Dataset Driven Evaluation

Evaluation datasets are stored as JSONL files.

Example:

```json
{
  "input": "What is Kubernetes?",
  "expected_output": "Kubernetes is an open-source container orchestration platform."
}
```

Benefits:

- Repeatable evaluations
- Regression testing
- Model upgrade validation
- CI/CD integration

---

## Enterprise Use Cases

### 1. Model Upgrade Validation

Validate a candidate model before production rollout.

Example:

```text
Current Model: GPT-4.1-nano
Candidate Model: GPT-4.1-mini
```

DeepEval measures quality metrics for both models using the same evaluation dataset and determines whether the upgrade should be promoted.

---

### 2. Prompt Regression Testing

Validate prompt changes before deployment.

Example:

```text
Prompt V1:
You are an HR assistant.

Prompt V2:
You are a helpful and concise HR assistant.
```

Evaluation results determine whether the prompt modification improves or degrades response quality.

---

### 3. RAG Evaluation

Validate retrieval configuration changes.

Example:

```text
Azure AI Search

Top K = 3
vs
Top K = 10
```

Metrics such as Faithfulness, Context Precision, and Context Recall help determine which retrieval strategy produces better grounded responses.

---

## Project Structure

```text
deepeval-llm-evaluation-platform
│
├── README.md
├── requirements.txt
├── .env
│
├── config/
│   └── thresholds.yaml
│
├── datasets/
│   └── devops_eval.jsonl
│
├── reports/
│   └── .gitkeep
│
└── src/
    ├── azure_openai_client.py
    ├── evaluator.py
    ├── report_generator.py
    └── run_eval.py
```

---

## Technologies Used

- Azure OpenAI
- GPT-4.1-nano
- GPT-4.1-mini
- DeepEval
- Langfuse
- Python
- YAML
- JSONL

---

## Running the Project

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Execute evaluation:

```bash
python src/evaluator.py
```

---

## Sample Output

```text
QUESTION : What is Kubernetes?

TARGET MODEL : gpt-4.1-nano

ANSWER_RELEVANCY
Score=1.00 Threshold=0.80

STATUS : PASS
```

---

## Key Learnings

- Implemented LLM-as-a-Judge evaluation using Azure OpenAI.
- Automated quality regression testing for GenAI applications.
- Built configurable quality gates using DeepEval thresholds.
- Integrated Langfuse for evaluation observability and scoring.
- Established a framework for model upgrade validation, prompt regression testing, and RAG quality evaluation.

---
