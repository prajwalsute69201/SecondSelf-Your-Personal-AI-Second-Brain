---
id: 20261204T145651Z_c3bcb060
title: Retrieval-Augmented Generation for NLP
category: Resources
tags:
- retrieval-augmented-generation
- knowledge-intensive-nlp
- nlp-research
- arxiv
summary: The paper introduces Retrieval‑Augmented Generation models that combine a
  parametric seq2seq language model with a dense Wikipedia index, achieving state‑of‑the‑art
  results on knowledge‑intensive NLP tasks.
source_type: link
source_origin: https://arxiv.org/abs/2005.11401
created_at: '2026-12-04T14:56:51.258157+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T145652Z_937a8fcb
  target_title: SentenceTransformers library documentation
  score: 0.558
- target_id: 20261204T144727Z_83ea4b5e
  target_title: SecondSelf AI Brain Project
  score: 0.533
---

# Retrieval-Augmented Generation for NLP

> **Summary:** The paper introduces Retrieval‑Augmented Generation models that combine a parametric seq2seq language model with a dense Wikipedia index, achieving state‑of‑the‑art results on knowledge‑intensive NLP tasks.  
> **Source:** https://arxiv.org/abs/2005.11401

## Content
[2005.11401] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

Abstract page for arXiv paper 2005.11401: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

[2005.11401] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
Skip to main content
Search
Search arXiv
Press Enter to search ·
Advanced search
Computer Science > Computation and Language
arXiv:2005.11401
(cs)
[Submitted on 22 May 2020 (
v1
), last revised 12 Apr 2021 (this version, v4)]
Title:
Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
Authors:
Patrick Lewis
,
Ethan Perez
,
Aleksandra Piktus
,
Fabio Petroni
,
Vladimir Karpukhin
,
Naman Goyal
,
Heinrich Küttler
,
Mike Lewis
,
Wen-tau Yih
,
Tim Rocktäschel
,
Sebastian Riedel
,
Douwe Kiela
View a PDF of the paper titled Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, by Patrick Lewis and 11 other authors
View PDF
HTML (experimental)
Abstract:
Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures. Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems. Pre-trained models with a differentiable access mechanism to explicit non-parametric memory can overcome this issue, but have so far been only investigated for extractive downstream tasks. We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG) -- models which combine pre-trained parametric and non-parametric memory for language generation. We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever. We compare two RAG formulations, one which conditions on the same retrieved passages across the whole generated sequence, the other can use different passages per token. We fine-tune and evaluate our models on a wide range of knowledge-intensive NLP tasks and set the state-of-the-art on three open domain QA tasks, outperforming parametric seq2seq models and task-specific retrieve-and-extract architectures. For language generation tasks, we find that RAG models generate more specific, diverse and factual language than a state-of-the-art parametric-only seq2seq baseline.
Comments:
Accepted at NeurIPS 2020
Subjects:
Computation and Language (cs.CL)
; Machine Learning (cs.LG)
Cite as:
arXiv:2005.11401
[cs.CL]
(or
arXiv:2005.11401v4
[cs.CL]
for this version)
https://doi.org/10.48550/arXiv.2005.11401
Focus to learn more
arXiv-issued DOI via DataCite
Submission history
From: Patrick Lewis [
view email
]
[v1]
Fri, 22 May 2020 21:34:34 UTC (698 KB)
[v2]
Mon, 7 Dec 2020 16:23:06 UTC (767 KB)
[v3]
Mon, 29 Mar 2021 10:12:16 UTC (767 KB)
[v4]
Mon, 12 Apr 2021 15:42:18 UTC (767 KB)
Full-text links:
Access Paper:
View a PDF of the paper titled Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, by Patrick Lewis and 11 other authors
View PDF
HTML (experimental)
TeX Source
view license
Additional Features
Audio Summary
Current browse context:
cs.CL
< prev
|
next >
new
|
recent
|
2020-05
Change to browse by:
cs
cs.LG
References & Citations
SciX
Google Scholar
Semantic Scholar
13 blog links
(
what is this?
)
DBLP
- CS Bibliography
listing
|
bibtex
Ethan Perez
Aleksandra Piktus
Fabio Petroni
Vladimir Karpukhin
Naman Goyal
…
export BibTeX citation
Loading...
BibTeX formatted citation
×
loading...
Data provided by:
Bookmark
Bibliographic Tools
Bibliographic and Citation Tools
Bibliographic Explorer Toggle
Bibliographic Explorer
(
What is the Explorer?
)
Connected Papers Toggle
Connected Papers
(
What is Connected Papers?
)
Litmaps Toggle
Litmaps
(
What is Litmaps?
)
scite.ai Toggle
scite Smart Citations
(
What are Smart Citations?
)
Code, Data, Media
Code, Data and Media Associated with this Article
alphaXiv Toggle
alphaXiv
(
What is alphaXiv?
)
Links to Code Toggle
CatalyzeX Code Finder for Papers
(
What is CatalyzeX?
)
DagsHub Toggle
DagsHub
(
What is DagsHub?
)
GotitPub Toggle
Gotit.pub
(
What is GotitPub?
)
Huggingface Toggle
Hugging Face
(
What is Huggingface?
)
ScienceCast Toggle
ScienceCast
(
What is ScienceCast?
)
Demos
Demos
Replicate Toggle
Replicate
(
What is Replicate?
)
Spaces Toggle
Hugging Face Spaces
(
What is Spaces?
)
Spaces Toggle
TXYZ.AI
(
What is TXYZ.AI?
)
Related Papers
Recommenders and Search Tools
Link to Influence Flower
Influence Flower
(
What are Influence Flowers?
)
Core recommender toggle
CORE Recommender
(
What is CORE?
)
Author
Venue
Institution
Topic
About arXivLabs
arXivLabs: experimental projects with community collaborators
arXivLabs is a framework that allows collaborators to develop and share new arXiv features directly on our website.
Both individuals and organizations that work with arXivLabs have embraced and accepted our values of openness, community, excellence, and user data privacy. arXiv is committed to these values and only works with partners that adhere to them.
Have an idea for a project that will add value for arXiv's community?
Learn more about arXivLabs
.
Which authors of this paper are endorsers?
|
Disable MathJax
(
What is MathJax?
)

## Related Notes
- [[SentenceTransformers library documentation]] (`20261204T145652Z_937a8fcb`, similarity: `0.56`)
- [[SecondSelf AI Brain Project]] (`20261204T144727Z_83ea4b5e`, similarity: `0.53`)
