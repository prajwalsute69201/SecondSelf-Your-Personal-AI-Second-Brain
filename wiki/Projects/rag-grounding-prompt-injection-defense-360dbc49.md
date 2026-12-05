---
id: 20261204T150941Z_360dbc49
title: RAG Grounding & Prompt Injection Defense
category: Projects
tags:
- rag-grounding
- prompt-injection
- hybrid-scoring
- code-mod
summary: Implement XML-wrapped wiki excerpts with hybrid cosine/keyword scoring and
  a score threshold to prevent Llama 3 hallucinations in ask.py.
source_type: note
source_origin: cli
created_at: '2026-12-04T15:09:41.163099+00:00'
updated_at: '2026-12-05T11:54:05.267115+00:00'
links: []
---

# RAG Grounding & Prompt Injection Defense

> **Summary:** Implement XML-wrapped wiki excerpts with hybrid cosine/keyword scoring and a score threshold to prevent Llama 3 hallucinations in ask.py.  
> **Source:** cli

## Content
RAG Grounding and Prompt Injection Defense: Wrap retrieved wiki excerpts inside XML <note> boundaries in ask.py, use hybrid scoring (0.85 cosine + 0.15 keyword overlap), and short-circuit below RAG_MIN_SCORE so Llama 3 never hallucinates.

## Related Notes
