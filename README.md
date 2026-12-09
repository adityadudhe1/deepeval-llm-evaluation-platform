# DeepEval LLM Evaluation Platform

## Objective

Validate LLM quality before production deployment using DeepEval.

## Architecture

Dataset
  ↓
GPT-4.1-nano
  ↓
DeepEval
  ↓
GPT-4.1-mini (Judge)
  ↓
Pass / Fail Report

## Metrics

- Answer Relevancy
- Faithfulness
- Hallucination

## Execution

python src/run_eval.py
