---
title: "SCOPE: A Lightweight-training LLM Framework for Air Traffic Control Readback Monitoring"
type: paper
date: 2026-12-31
published: 2026-05-28
authors: [Qihan Deng, Minghua Zhang, Yang Yang, Zhenyu Gao]
source: "https://arxiv.org/abs/2605.29543"
arxiv: 2605.29543
tags: [readback, atm, llm-agents, readback-monitoring]
model: "qwen3:8b"
---

# SCOPE: A Lightweight-training LLM Framework for Air Traffic Control Readback Monitoring

_Qihan Deng, Minghua Zhang, Yang Yang, Zhenyu Gao · 2026-05-28 · [source](https://arxiv.org/abs/2605.29543)_

**One line:** SCOPE introduces a lightweight-training LLM framework for ATC readback monitoring, achieving 91.05% accuracy in open-set detection and 96.63% correction rate with low-latency responses.

## Problem

Readback anomalies are implicated in ~80% of aviation incidents (NASA, 2022), exacerbated by rising traffic volume and cognitive workload. Traditional rule-based and ML approaches struggle with variable ATC phraseology, while existing LLM methods face deployment and computational barriers.

## Method

SCOPE couples a plug-in open-set classifier (POC) with in-context learning (ICL) using DEAR strategy and ATCoT reasoning. It leverages a frozen LLM with lightweight classification, KNN scoring, and structured correction for open-set detection.

## Data

Experiments on semi-synthetic communication datasets (ATCO2, ATSIU, APCP) compared to baselines like BERT, LSTM, and ICL. Metrics include accuracy (91.05%), F1 (91.01%), and correction rate (96.63%).

## Results

Under few-shot setting, SCOPE achieves 91.05% accuracy and 96.63% correction rate, outperforming baselines. It provides explanations for decisions and maintains low-latency (3.17s) for operational deployment.

## Limitations

Known classes (Correct/Incorrect readbacks) show partial overlap in feature space, requiring POC as a prior rather than standalone classifier. Performance depends heavily on example quality and retrieval strategies.

## Relevance to my work

This framework addresses critical safety gaps in ATM by enabling interpretable, real-time readback monitoring. Its lightweight design and open-set capabilities align with agentic AI goals for aviation systems.

## Key terms

large language model, open-set classification, in-context learning, air traffic control, readback monitoring, semantic reasoning, plug-in classifier

## Confidence and gaps

Low confidence in full completeness due to trimmed text; missing details on exact dataset sizes and baseline comparisons.

- The text was trimmed to fit the model's context: the beginning and the end were kept.
