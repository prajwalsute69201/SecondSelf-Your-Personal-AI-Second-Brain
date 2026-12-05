---
id: 20261204T145652Z_937a8fcb
title: SentenceTransformers library documentation
category: Resources
tags:
- sentence-transformers
- embedding-models
- nlp
- python-library
- documentation
summary: Comprehensive guide to using and fine‑tuning the SentenceTransformers Python
  library for text, image, audio, and multimodal embeddings, reranking, and retrieval
  applications.
source_type: link
source_origin: https://www.sbert.net/
created_at: '2026-12-04T14:56:52.084110+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T145651Z_c3bcb060
  target_title: Retrieval-Augmented Generation for NLP
  score: 0.558
- target_id: 20261204T144734Z_09eab586
  target_title: Q3 Hackathon Retrospective
  score: 0.529
- target_id: 20261204T144734Z_41d0567b
  target_title: Cosine Similarity and Embedding Normalization
  score: 0.522
- target_id: 20261204T144727Z_83ea4b5e
  target_title: SecondSelf AI Brain Project
  score: 0.479
---

# SentenceTransformers library documentation

> **Summary:** Comprehensive guide to using and fine‑tuning the SentenceTransformers Python library for text, image, audio, and multimodal embeddings, reranking, and retrieval applications.  
> **Source:** https://www.sbert.net/

## Content
SentenceTransformers Documentation — Sentence Transformers  documentation

SentenceTransformers Documentation — Sentence Transformers documentation
SentenceTransformers Documentation
Edit on GitHub
Hint
Sentence Transformers v6.3 introduces token-pooling-aware (
docs
) and Matryoshka training (
docs
) for multi-vector models, helping you retain retrieval quality with less memory/disk space. This release also adds optional kernels (
docs
) for faster scoring, token pooling, and transformer backbones, plus native AWS Neuron inference (
docs
). Read the
token pooling blog post
for the method and experiments, and the
v6.3 Release Notes
for examples and all changes.
SentenceTransformers Documentation
ï
Sentence Transformers (a.k.a. SBERT) is the go-to Python module for using and training state-of-the-art embedding and reranker models.
It can be used to compute embeddings from text, images, audio, or video using Sentence Transformer models (
quickstart
), to calculate similarity scores using Cross-Encoder (a.k.a. reranker) models (
quickstart
), to generate sparse embeddings using Sparse Encoder models (
quickstart
), or to compute token-level embeddings for ColBERT-style late-interaction retrieval using Multi-Vector Encoder models (
quickstart
). This unlocks a wide range of applications, including
semantic search
,
semantic textual similarity
, and
paraphrase mining
.
A wide selection of over
25,000 pre-trained Sentence Transformers models
are available for immediate use on ð¤ Hugging Face, including many of the state-of-the-art models from the
Massive Text Embeddings Benchmark (MTEB) leaderboard
. Additionally, it is easy to train or finetune your own
embedding models
,
reranker models
,
sparse encoder models
, or
multi-vector encoder models
using Sentence Transformers, enabling you to create custom models for your specific use cases.
Sentence Transformers was created by
UKP Lab
and is being maintained by
ð¤ Hugging Face
. Donât hesitate to open an issue on the
Sentence Transformers repository
if something is broken or if you have further questions.
Usage
ï
See also
See the
Quickstart
for more quick information on how to use Sentence Transformers.
Working with Sentence Transformer models is straightforward:
Installation
You can install
sentence-transformers
using pip:
pip
install
-
U
sentence
-
transformers
We recommend
Python 3.10+
and
PyTorch 1.11.0+
. See
installation
for further installation options.
Tip
Log in with
hf
auth
login
for higher Hugging Face Hub rate limits and access to private or gated models your account can read. See the
login instructions
.
Embedding Models
Text
from
sentence_transformers
import
SentenceTransformer
model
=
SentenceTransformer
(
"Qwen/Qwen3-Embedding-0.6B"
)
query
=
"Which planet is known as the Red Planet?"
documents
=
[
"Jupiter is the largest planet in our solar system."
,
"Mars gets its reddish color from iron minerals in its soil."
,
"Photosynthesis lets plants turn sunlight into energy."
,
]
query_embedding
=
model
.
encode_query
(
query
)
document_embeddings
=
model
.
encode_document
(
documents
)
print
(
query_embedding
.
shape
,
document_embeddings
.
shape
)
# (1024,) (3, 1024)
scores
=
model
.
similarity
(
query_embedding
,
document_embeddings
)[
0
]
for
index
in
scores
.
argsort
(
descending
=
True
):
print
(
f
"
{
scores
[
index
]
:
.4f
}
:
{
documents
[
index
]
}
"
)
# 0.6115: Mars gets its reddish color from iron minerals in its soil.
# 0.4360: Jupiter is the largest planet in our solar system.
# 0.1893: Photosynthesis lets plants turn sunlight into energy.
Multimodal
from
sentence_transformers
import
SentenceTransformer
model
=
SentenceTransformer
(
"google/embeddinggemma-2"
)
query_embeddings
=
model
.
encode_query
([
"A green car parked in front of a yellow building"
,
"A bee on a pink flower"
,
])
document_embeddings
=
model
.
encode_document
([
"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
,
"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg"
,
])
print
(
query_embeddings
.
shape
,
document_embeddings
.
shape
)
# (2, 768) (2, 768)
similarities
=
model
.
similarity
(
query_embeddings
,
document_embeddings
)
print
(
similarities
)
# tensor([[0.7468, 0.5783],
# [0.6254, 0.8070]])
Reranker Models
Text
from
sentence_transformers
import
CrossEncoder
# 1. Load a pretrained CrossEncoder model
model
=
CrossEncoder
(
"cross-encoder/ms-marco-MiniLM-L6-v2"
)
# The texts for which to predict similarity scores
query
=
"How many people live in Berlin?"
passages
=
[
"Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers."
,
"Berlin has a yearly total of about 135 million day visitors, making it one of the most-visited cities in the European Union."
,
"In 2013 around 600,000 Berliners were registered in one of the more than 2,300 sport and fitness clubs."
,
]
# 2a. Either predict scores pairs of texts
scores
=
model
.
predict
([(
query
,
passage
)
for
passage
in
passages
])
print
(
scores
)
# => [8.607139 5.506266 6.352977]
# 2b. Or rank a list of passages for a query
ranks
=
model
.
rank
(
query
,
passages
,
return_documents
=
True
)
print
(
"Query:"
,
query
)
for
rank
in
ranks
:
print
(
f
"- #
{
rank
[
'corpus_id'
]
}
(
{
rank
[
'score'
]
:
.2f
}
):
{
rank
[
'text'
]
}
"
)
"""
Query: How many people live in Berlin?
- #0 (8.61): Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.
- #2 (6.35): In 2013 around 600,000 Berliners were registered in one of the more than 2,300 sport and fitness clubs.
- #1 (5.51): Berlin has a yearly total of about 135 million day visitors, making it one of the most-visited cities in the European Union.
"""
Multimodal
from
sentence_transformers
import
CrossEncoder
# 1. Load a multimodal CrossEncoder model
model
=
CrossEncoder
(
"Qwen/Qwen3-VL-Reranker-2B"
)
# 2. Rank images by relevance to a text query
query
=
"A green car parked in front of a yellow building"
documents
=
[
# Image documents (URL or local file path)
"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
,
"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg"
,
# Text document
"A vintage Volkswagen Beetle painted in bright green sits in a driveway."
,
# Combined text + image document
{
"text"
:
"A car in a European city"
,
"image"
:
"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
,
},
]
rankings
=
model
.
rank
(
query
,
documents
)
for
rank
in
rankings
:
print
(
f
"
{
rank
[
'score'
]
:
.4f
}
\t
(document
{
rank
[
'corpus_id'
]
}
)"
)
"""
0.9375 (document 0)
0.5000 (document 3)
-1.2500 (document 2)
-2.4375 (document 1)
"""
Sparse Encoder Models
Text
from
sentence_transformers
import
SparseEncoder
# 1. Load a pretrained SparseEncoder model
model
=
SparseEncoder
(
"naver/splade-cocondenser-ensembledistil"
)
# The sentences to encode
sentences
=
[
"The weather is lovely today."
,
"It's so sunny outside!"
,
"He drove to the stadium."
,
]
# 2. Calculate sparse embeddings by calling model.encode()
embeddings
=
model
.
encode
(
sentences
)
print
(
embeddings
.
shape
)
# [3, 30522] - sparse representation with vocabulary size dimensions
# 3. Calculate the embedding similarities
similarities
=
model
.
similarity
(
embeddings
,
embeddings
)
print
(
similarities
)
# tensor([[ 35.629, 9.154, 0.098],
# [ 9.154, 27.478, 0.019],
# [ 0.098, 0.019, 29.553]])
# 4. Check sparsity stats
stats
=
SparseEncoder
.
sparsity
(
embeddings
)
print
(
f
"Sparsity:
{
stats
[
'sparsity_ratio'
]
:
.2%
}
"
)
# Sparsity: 99.84%
Multimodal
from
sentence_transformers
import
SparseEncoder
model
=
SparseEncoder
(
"naver/v-splade-efficient"
,
trust_remote_code
=
True
)
queries
=
[
"A contour plot with shaded confidence regions"
,
"How much was spent on natural resources in 1971?"
,
]
images
=
[
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc1.jpg"
,
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc2.jpg"
,
]
query_embeddings
=
model
.
encode_query
(
queries
)
document_embeddings
=
model
.
encode_document
(
images
)
similarities
=
model
.
similarity
(
query_embeddings
,
document_embeddings
)
print
(
similarities
)
# tensor([[1.9358, 0.0000],
# [0.0000, 2.6950]], device='cuda:0')
Multi-Vector Encoder Models
Text
from
sentence_transformers
import
MultiVectorEncoder
# 1. Load a pretrained MultiVectorEncoder model
model
=
MultiVectorEncoder
(
"lightonai/LateOn"
)
queries
=
[
"What is the capital of France?"
]
documents
=
[
"Paris is the capital of France."
,
"Berlin is the capital of Germany."
,
]
# 2. Encode queries and documents (note the asymmetric encode_query / encode_document split)
query_embeddings
=
model
.
encode_query
(
queries
)
document_embeddings
=
model
.
encode_document
(
documents
)
# Each entry is a 2D tensor of shape (num_tokens_i, embedding_dim), variable-length per input.
print
(
query_embeddings
[
0
]
.
shape
)
# torch.Size([10, 128])
# 3. Score with MaxSim
scores
=
model
.
similarity
(
query_embeddings
,
document_embeddings
)
print
(
scores
)
# tensor([[9.1129, 8.8769]], device='cuda:0')
Multimodal
from
sentence_transformers
import
MultiVectorEncoder
# 1. Load a model that matches text queries against page images, no OCR step
model
=
MultiVectorEncoder
(
"vidore/colqwen2.5-v0.2"
)
queries
=
[
"What is the variable represented on the y-axis of the graph?"
,
"Total outlay is maximum in which year?"
,
]
# Image documents are passed as URLs, local paths, or PIL images
images
=
[
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc1.jpg"
,
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc2.jpg"
,
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc3.jpg"
,
"https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main/doc4.jpg"
,
]
# 2. Encode with the same two calls as for text
query_embeddings
=
model
.
encode_query
(
queries
)
document_embeddings
=
model
.
encode_document
(
images
)
# A page yields far more vectors than a query: one per image patch
print
(
query_embeddings
[
0
]
.
shape
,
document_embeddings
[
0
]
.
shape
)
# torch.Size([25, 128]) torch.Size([755, 128])
# 3. Score query text tokens against document image patches with MaxSim
scores
=
model
.
similarity
(
query_embeddings
,
document_embeddings
)
print
(
scores
)
# tensor([[13.8672, 12.3115, 12.1670, 11.0293],
# [ 7.2012, 14.7207, 6.9414, 6.9746]])
What Next?
ï
Consider reading one of the following sections to answer the related questions:
Embedding Models:
How to
use
Sentence Transformer models?
Sentence Transformers > Usage
What Sentence Transformer
models
can I use?
Sentence Transformers > Pretrained Models
How do I make Sentence Transformer models
faster
?
Sentence Transformers > Speeding up Inference
How do I
train/finetune
a Sentence Transformer model?
Sentence Transformers > Training Overview
Reranker Models:
How to
use
Cross Encoder models?
Cross Encoder > Usage
What Cross Encoder
models
can I use?
Cross Encoder > Pretrained Models
How do I make Cross Encoder models
faster
?
Cross Encoder > Speeding up Inference
How do I
train/finetune
a Cross Encoder model?
Cross Encoder > Training Overview
Sparse Encoder Models:
How to
use
Sparse Encoder models?
Sparse Encoder > Usage
What Sparse Encoder
models
can I use?
Sparse Encoder > Pretrained Models
How do I make Sparse Encoder models
faster
?
Sparse Encoder > Speeding up Inference
How do I
train/finetune
a Sparse Encoder model?
Sparse Encoder > Training Overview
How do I
integrate
Sparse Encoder models with search engines?
Sparse Encoder > Vector Database Integration
Multi-Vector Encoder Models:
How to
use
Multi-Vector Encoder models?
Multi-Vector Encoder > Usage
What Multi-Vector Encoder
models
can I use?
Multi-Vector Encoder > Pretrained Models
How do I make Multi-Vector Encoder models
faster
?
Multi-Vector Encoder > Speeding up Inference
How do I
train/finetune
a Multi-Vector Encoder model?
Multi-Vector Encoder > Training Overview
Companion Blog Posts
ï
The following Hugging Face blog posts complement this documentation with narrative walkthroughs and full training examples:
Model types:
Multi-Vector (Late Interaction) Embedding Models
: an introduction to late interaction and the Multi-Vector Encoder model family.
Training guides:
Training and Finetuning Embedding Models
: end-to-end training of bi-encoder embedding models.
Training and Finetuning Reranker Models
: training Cross Encoder (reranker) models.
Training and Finetuning Sparse Embedding Models
: training SPLADE and other sparse encoders.
Training and Finetuning Multi-Vector Embedding Models
: training ColBERT-style late-interaction models.
Multimodal:
Multimodal Embedding & Reranker Models
: text, image, audio, and video models through a single API.
Training and Finetuning Multimodal Embedding & Reranker Models
: finetuning a multimodal embedding model for Visual Document Retrieval.
Efficiency techniques:
Introduction to Matryoshka Embedding Models
: variable-size embeddings that truncate gracefully.
Train 400x faster Static Embedding Models
: attention-free CPU-friendly embedding models.
Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval
: post-training compression of embedding vectors.
Citing
ï
If you find this repository helpful, feel free to cite our publication
Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
:
@inproceedings
{
reimers-2019-sentence-bert
,
title
=
"Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"
,
author
=
"Reimers, Nils and Gurevych, Iryna"
,
booktitle
=
"Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing"
,
month
=
"11"
,
year
=
"2019"
,
publisher
=
"Association for Computational Linguistics"
,
url
=
"https://arxiv.org/abs/1908.10084"
,
}
If you use one of the multilingual models, feel free to cite our publication
Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation
:
@inproceedings
{
reimers-2020-multilingual-sentence-bert
,
title
=
"Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation"
,
author
=
"Reimers, Nils and Gurevych, Iryna"
,
booktitle
=
"Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing"
,
month
=
"11"
,
year
=
"2020"
,
publisher
=
"Association for Computational Linguistics"
,
url
=
"https://arxiv.org/abs/2004.09813"
,
}
If you use the code for
data augmentation
, feel free to cite our publication
Augmented SBERT: Data Augmentation Method for Improving Bi-Encoders for Pairwise Sentence Scoring Tasks
:
@inproceedings
{
thakur-2020-AugSBERT
,
title
=
"Augmented {SBERT}: Data Augmentation Method for Improving Bi-Encoders for Pairwise Sentence Scoring Tasks"
,
author
=
"Thakur, Nandan and Reimers, Nils and Daxenberger, Johannes and Gurevych, Iryna"
,
booktitle
=
"Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies"
,
month
=
jun
,
year
=
"2021"
,
address
=
"Online"
,
publisher
=
"Association for Computational Linguistics"
,
url
=
"https://www.aclweb.org/anthology/2021.naacl-main.28"
,
pages
=
"296--310"
,
}

## Related Notes
- [[Retrieval-Augmented Generation for NLP]] (`20261204T145651Z_c3bcb060`, similarity: `0.56`)
- [[Q3 Hackathon Retrospective]] (`20261204T144734Z_09eab586`, similarity: `0.53`)
- [[Cosine Similarity and Embedding Normalization]] (`20261204T144734Z_41d0567b`, similarity: `0.52`)
- [[SecondSelf AI Brain Project]] (`20261204T144727Z_83ea4b5e`, similarity: `0.48`)
