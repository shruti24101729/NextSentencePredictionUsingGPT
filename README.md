# Next Sentence Prediction using GPT-2

## Overview

This project implements a **Next Sentence Prediction (NSP) system using
GPT-2**, a transformer-based generative language model. The model is
fine-tuned on the **Gutenberg--BookCorpus Cleaned English Dataset** to
learn contextual relationships between sentences and generate coherent
text continuations.

Unlike traditional NSP tasks used in BERT, this implementation treats
the task as a **causal language modeling problem**, where the model
predicts the most probable continuation of a given sentence.

The system uses **HuggingFace Transformers**, fine-tunes GPT-2 on
sentence pairs, and evaluates results using **BERTScore and
Perplexity**.

------------------------------------------------------------------------

## Project Objectives

-   Train a GPT-2 model to predict the next sentence given a previous
    sentence
-   Convert raw text into input--target sentence pairs
-   Fine‑tune GPT‑2 using causal language modeling
-   Evaluate generated sentences using semantic similarity metrics
-   Demonstrate contextual learning ability of transformer models

------------------------------------------------------------------------

## Dataset

**Gutenberg--BookCorpus Cleaned English Dataset**

This dataset contains narrative English text collected from:

-   Public domain books
-   Long contextual passages
-   Natural sentence order

It is suitable for language modeling because it preserves **contextual
flow between sentences**.

Dataset: `incredible45/Gutenberg-BookCorpus-Cleaned-Data-English`

------------------------------------------------------------------------

## Methodology

### 1. Data Preparation

1.  Extract raw text from dataset\
2.  Split text into sentences using NLTK\
3.  Create sentence pairs

Example

Input: The sun slowly disappeared behind the hills.

Target: The sky turned orange and purple.

------------------------------------------------------------------------

### 2. Tokenization

GPT‑2 tokenizer (Byte Pair Encoding) is used.

Key settings:

`tokenizer.pad_token = tokenizer.eos_token`

Input format:

`input sentence + <eos> + target sentence`

This allows the model to learn sentence continuation.

------------------------------------------------------------------------

### 3. Model Architecture

Model used: **GPT‑2 (Decoder‑only Transformer)**

Features:

-   Masked self‑attention
-   Causal language modeling
-   Byte‑level token embeddings

Library:

`transformers.GPT2LMHeadModel`

------------------------------------------------------------------------

### 4. Training

Dataset split:

-   Training set: 90%
-   Validation set: 10%

Training configuration:

-   Learning Rate: 5e‑5
-   Batch Size: 2
-   Epochs: 10
-   Weight Decay: 0.01

Training is performed using HuggingFace **Trainer API**.

------------------------------------------------------------------------

### 5. Sentence Generation

The trained model generates sentence continuation using:

`model.generate()`

Example:

Input: The old castle stood silently on the hill.

Generated: The wind whispered through the broken windows.

------------------------------------------------------------------------

## Evaluation Metrics

### BERTScore

Measures semantic similarity between generated and reference sentences.

Example:

Precision: 0.89\
Recall: 0.87\
F1 Score: 0.88

------------------------------------------------------------------------

### Perplexity

Measures how well the model predicts next tokens.

Formula:

Perplexity = exp(loss)

Lower perplexity indicates better performance.

Example:

Perplexity: 18.7

------------------------------------------------------------------------

## Project Structure

Next-Sentence-Prediction-GPT/

-   nextSentencePredictionusingGpt.ipynb
-   README.md
-   requirements.txt
-   gpt-nsp/
    -   model checkpoints

------------------------------------------------------------------------

## Installation

Clone repository

git clone https://github.com/yourusername/next-sentence-gpt.git

Install dependencies

pip install transformers datasets nltk bert-score torch

------------------------------------------------------------------------

## Example Usage

Input:

The storm clouds gathered over the city.

Output:

Lightning flashed across the dark sky.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   PyTorch
-   HuggingFace Transformers
-   HuggingFace Datasets
-   NLTK
-   BERTScore

------------------------------------------------------------------------

## Author

Shruti Jaiswal\
Master's in Data Science
