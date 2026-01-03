## Executive Summary

This lecture details the paradigm shift from static word embeddings to the pretraining of entire neural architectures, which has fundamentally redefined the "state-of-the-art" across natural language processing. By training massive Transformers on reconstruction tasks like masked language modeling or next-token prediction, models learn deep representations of syntax, semantics, and world knowledge from trillions of unlabeled words. This study guide explores the three primary pretraining architectures—Encoders, Decoders, and Encoder-Decoders—and the emergent properties, such as in-context learning, that arise at extreme scales.

## Detailed Technical Narrative

### 1. Subword Modeling: Addressing the Finite Vocabulary Problem

Traditional models assumed a fixed vocabulary $V$ built from training data, mapping novel or rare words to a universal "Unknown" ([UNK]) token. This is highly inefficient for morphologically rich languages; for instance, a single Swahili verb can have over 300 conjugations.

The dominant solution is **Byte-Pair Encoding (BPE)**, which learns a vocabulary of subword units.

* **Algorithm:** Start with a character-level vocabulary. Iteratively merge the most frequently adjacent pairs into new subword tokens until the desired vocabulary size is reached.
* **Intuition:** Common words (e.g., "hat") remain whole, while rare variations (e.g., "taaaaasty") are split into meaningful substrings (e.g., "taa##", "aaa##", "sty"). This prevents information loss from [UNK] tokens and handles novel derivational morphology like "Transformerify".

### 2. From Static to Contextual Representations

The distributional hypothesis states "you shall know a word by the company it keeps". However, static embeddings (Word2Vec) assign a single vector to a word regardless of context, failing on polysemy.

* **Static Limitation:** In "I record the record," both instances of "record" share one vector.
* **Contextual Pretraining:** Instead of only pretraining the input embeddings, we pretrain all network parameters. This provides a "strong parameter initialization" that keeps fine-tuning close to a high-generalization local minimum.

### 3. Three Archetypes of Pretraining

**A. Encoders (e.g., BERT)**
Encoders utilize bidirectional context, making standard language modeling (predicting the next word) trivial because the model can "see" the answer.

* **Masked Language Modeling (MLM):** A fraction (typically 15%) of tokens are masked. The model must reconstruct the original tokens $x$ from the corrupted input $\tilde{x}$.

$$p_{\theta}(x|\tilde{x})$$

* **The BERT Formula:** To prevent the model from only focusing on [MASK] tokens, 80% of targets are replaced with [MASK], 10% with a random word, and 10% remain unchanged.

**B. Encoder-Decoders (e.g., T5)**
These models are designed for tasks involving an input and a generated output.

* **Span Corruption:** Rather than masking individual tokens, contiguous spans of text are replaced with unique sentinel tokens (e.g., `<X>`, `<Y>`). The decoder then generates only the missing spans.
* **Implicit Retrieval:** T5 exhibits "retrieval from parameters," where it can answer trivia questions (e.g., "When was FDR born?") by accessing knowledge stored in its weights from pretraining.

**C. Decoders (e.g., GPT)**
Decoders use unidirectional context (causal masking) to model the probability of a sequence.

$$p_{\theta}(w_t|w_{1:t-1})$$

* **In-Context Learning (ICL):** At massive scales (GPT-3, 175B parameters), models can perform "pattern matching" on examples provided in the prompt without any gradient updates.
* **Chain of Thought (CoT):** By prompting the model to "show its work" (intermediate steps), performance on complex reasoning tasks improves significantly.

## Mathematical Formalism: Linear Head for Fine-Tuning

When adapting a pretrained model for a downstream task (e.g., sentiment analysis), we typically discard the pretraining reconstruction head and add a task-specific linear layer. Let $h_T$ be the final hidden state of the model:

$$y \sim \text{softmax}(Ah_T + b)$$

Where $A$ and $b$ are randomly initialized parameters learned during the fine-tuning phase.

## Code Implementation: MLM Masking Logic

The following logic illustrates how a model like BERT processes masked inputs during pretraining.

```python
import torch

def apply_bert_masking(tokens, mask_prob=0.15):
    """
    Simulates the 80/10/10 masking strategy used in BERT.
    """
    labels = tokens.clone()
    # Create a probability matrix
    prob_matrix = torch.full(tokens.shape, mask_prob)
    masked_indices = torch.bernoulli(prob_matrix).bool()

    # 80% of the time, replace with [MASK]
    indices_replaced = torch.bernoulli(torch.full(tokens.shape, 0.8)).bool() & masked_indices
    tokens[indices_replaced] = MASK_TOKEN_ID

    # 10% of the time, replace with random token
    indices_random = torch.bernoulli(torch.full(tokens.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    random_tokens = torch.randint(len(vocab), tokens.shape, dtype=torch.long)
    tokens[indices_random] = random_tokens[indices_random]

    # The remaining 10% (masked_indices & ~indices_replaced & ~indices_random) 
    # keep the original token but are still predicted.
    
    return tokens, labels
```

## Contextual Enrichment

> **The Professor's Aside: The Scratch Pad Analogy**
> The professor compares **Chain of Thought (CoT)** prompting to a "scratch pad". By writing out intermediate steps, the model essentially increases the amount of computation dedicated to a problem, allowing it to decompose complex reasoning into manageable sub-problems.

* **External Reference:** **"Attention Is All You Need" (Vaswani et al., 2017):** Cited as the foundational architecture for all modern pretraining (Transformers).
* **Scaling Laws (Chinchilla):** Researchers at DeepMind discovered that models like GPT-3 were "oversized" relative to their data. They found that for every doubling of model size, the number of training tokens should also double.

## Key Terms Sidebar

* **Morphology:** The study of word structure and how words are formed.
* **Teacher Forcing:** A training method where the model is given the "ground truth" previous word to predict the next one.
* **Perplexity:** A metric for language models where lower values indicate the model is less "surprised" by the text.
* **Zero-Shot:** Performing a task without any examples, purely from instructions.
* **Causal Masking:** Ensuring a decoder cannot "peek" at future tokens during generation.

## Summary of Q&A

**Q: If we have three subword embeddings for a word like "tasty," how do we represent it?**
**A:** During processing, they are treated as separate tokens. To get a single representation of the word, one might average the contextual representations or use the embedding of the final subword.
**Q: Why does the starting point (pretraining) matter if we optimize with Gradient Descent anyway?**
**A:** Stochastic Gradient Descent (SGD) tends to stay relatively close to its initialization. Pretraining provides a starting point near local minima that generalize well to language-related tasks.
**Q: When is it better to train a model from scratch rather than fine-tuning?**
**A:** Almost never. Even with massive labeled data, it is usually better to "never stop pretraining"—broad pretraining, then domain-specific pretraining (e.g., on unlabeled medical text), and finally fine-tuning.