---
id: 20261204T144734Z_41d0567b
title: Cosine Similarity and Embedding Normalization
category: Resources
tags:
- cosine-similarity
- embedding-normalization
- sentence-transformers
- dot-product
summary: When sentence-transformers outputs L2-normalized vectors, cosine similarity
  simplifies to a dot product, and masking the diagonal to -1 avoids self-links while
  top-K capping limits graph density.
source_type: note
source_origin: cli
created_at: '2026-12-04T14:47:34.028681+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T145652Z_937a8fcb
  target_title: SentenceTransformers library documentation
  score: 0.522
---

# Cosine Similarity and Embedding Normalization

> **Summary:** When sentence-transformers outputs L2-normalized vectors, cosine similarity simplifies to a dot product, and masking the diagonal to -1 avoids self-links while top-K capping limits graph density.  
> **Source:** cli

## Content
Cosine Similarity and Embedding Normalization: When sentence-transformers outputs L2-normalized 384-d float32 vectors, cosine similarity reduces to a single dot product E @ q. Masking the diagonal to -1 prevents self-links and top-K capping prevents hairball graphs.

## Related Notes
- [[SentenceTransformers library documentation]] (`20261204T145652Z_937a8fcb`, similarity: `0.52`)
