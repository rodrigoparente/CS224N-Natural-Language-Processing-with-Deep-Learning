## Executive Summary

The core objective of this lecture is to establish a rigorous framework for evaluating Natural Language Processing (NLP) models, moving beyond simple accuracy to address the nuances of both close-ended and open-ended tasks. It examines the trade-offs between speed, cost, and trustworthiness across the model development lifecycle, from training to deployment. Finally, the lecture addresses critical modern challenges in Large Language Model (LLM) benchmarking, including data contamination, evaluation consistency, and inherent biases in automated metrics.

## The Desiderata of Performance Measurement

Evaluation is not a monolithic process; the "ideal" metric changes depending on the stage of the machine learning pipeline.

### The Development Pipeline

| Stage | Requirements | Rationale |
| --- | --- | --- |
| **Train** | Super fast, super cheap, **differentiable**. | Metrics must allow for backpropagation to optimize the loss function. |
| **Develop** | Fast, cheap, avoid shortcuts. | Necessary for high-parameter tuning and early stopping. |
| **Model Selection** | Comparative, reliable. | Used to decide which model (internal or external) performs best for a specific task. |
| **Deploy** | **Trustworthy**, task-specific, absolute. | High-stakes environment where a model must meet a fixed performance threshold (e.g., >95% accuracy) before production. |
| **Publish** | Reproducible, standardized, broad coverage. | Ensures academic papers are comparable over long periods (5–10 years), even if the metrics are somewhat crude. |

> **Professor's Intuition:** In the real world, you cannot change the task to fit the model's performance; in academia, we often balance difficulty so that baselines are neither too strong (making progress impossible to show) nor too weak (making the task trivial).

## Close-Ended Evaluation: Classification & Logic

Close-ended tasks have a limited number of potential answers, enabling automatic evaluation through standard ML metrics like accuracy, precision, recall, and F1-score.

### Key Benchmarks

* **Sentiment Analysis:** SST, IMDB (Binary classification).
* **Entailment (NLI):** SNLI (Determining if a hypothesis is implied by a text).
* **SuperGLUE:** A multi-task benchmark designed to measure "general language capabilities". Tasks include **BoolQ** (reading comprehension), **COPA** (cause and effect), and **WSC** (coreference resolution).

### The Challenge of Spurious Correlations

Models often achieve high performance by finding "shortcuts" rather than understanding the underlying logic.

* **Example:** In the SNLI dataset, researchers found that models could perform well by looking *only* at the hypothesis. Humans often wrote "contradiction" labels by simply adding a negation (e.g., "no", "never"), which the model learned as a statistical cue rather than a logical inference.

## Open-Ended Evaluation: Text Generation

Open-ended tasks (summarization, translation, dialogue) have a continuum of correct answers, making standard ML metrics insufficient.

### Content Overlap Metrics

These measure the lexical similarity between generated and human-written "gold" references.

* **BLEU (Bilingual Evaluation Understudy):** Focuses on precision; used primarily for translation.
* **ROUGE (Recall-Oriented Understudy for Gifting Evaluation):** Focuses on recall; used primarily for summarization.
* **Failure Case:** $n$-gram overlap cannot capture semantic meaning. A model saying "Heck no!" might have a high overlap score with "Heck yes!" despite having the opposite meaning.

### Model-Based Metrics

To capture semantics, we use learned representations.

* **BERTScore:** Computes similarity using contextual embeddings from BERT. It matches words in candidate and reference sentences by cosine similarity.
* **BLEURT:** A regression model based on BERT, fine-tuned on human ratings to predict the quality of a generation.

### Human Evaluation: The Gold Standard

While human judgment is the "gold standard" for text generation, it faces severe scalability issues:

* **Slow & Expensive:** Significant community effort is required for benchmarks like **Chatbot Arena**.
* **Low Agreement:** Even expert researchers often only agree **67%** of the time on subjective preferences.
* **Non-Reproducible:** Only about **5%** of human evaluations in NLP are easily repeatable due to insufficient experimental design documentation.

## Modern LLM Benchmarking

As models like GPT-4 and Gemini emerge, the field is moving toward holistic and "agentic" evaluations.

### MMLU (Massive Multitask Language Understanding)

This benchmark covers 57 diverse knowledge-intensive tasks (e.g., Abstract Algebra, Clinical Knowledge, Business Ethics).

* **Sensitivity:** Performance can vary wildly based on implementation. For example, Llama-65B scores **63.7%** on the HELM implementation but only **48.8%** on the Harness implementation due to different prompt formatting and decoding methods.

### LLM-as-a-Judge (Reference-Free Eval)

Using a strong model (like GPT-4) to evaluate other models.

* **AlpacaEval:** Generates win rates compared to a baseline. It is **100x cheaper** and **100x faster** than human evaluation.
* **Spurious Correlations in Evaluators:** LLM judges are biased toward **longer outputs** and **lists**. AlpacaEval 2.0 uses "Length Controlled" (LC) win rates to reweight win probabilities and mitigate this bias.

### Mathematical Formalism: Contamination Detection

To detect if a model was trained on its test set, we can look at average log-likelihoods over specific token sequences.

$$\text{Score} = \frac{1}{k} \sum_{x_i \in \text{min } K\% \text{ tokens}} \log p(x_i | \cdot)$$

If the probability of specific, rare token sequences is "too high," it suggests the model has seen that exact text during pre-training.

## Code Implementation: HumanEval

A nice feature of code evaluation is the ability to use functional test cases rather than fuzzy similarity.

```python
def solution(lst):
    """
    Given a non-empty list of integers, return the sum of all 
    odd elements that are in even positions.
    """
    # Prof's example implementation
    return sum(lst[i] for i in range(0, len(lst)) if i % 2 == 0 and lst[i] % 2 != 0)

# Metric: Pass@k (one of k generated outputs passes the unit tests)

```

## Sidebar: Key Terms

| Term | Definition |
| --- | --- |
| **ASO** | Pre-employment medical exam (mentioned in user context, irrelevant to lecture). |
| **ELO Rating** | A method used in Chatbot Arena to rank models based on head-to-head "wins" without every model needing to face every other model. |
| **Perplexity** | A measurement of how well a probability distribution predicts a sample; highly correlated with downstream task performance in LLMs. |
| **Contamination** | When test data "leaks" into the pre-training corpus, leading to artificially inflated performance scores. |
| **DynaBench** | A framework for dynamic test sets where humans try to "break" models in loops to avoid static dataset overfitting. |

## 7. Summary of Q&A

**Q: Does pre-training on BLEU scores cause the same semantic issues in blurt?**
**A:** The model uses a pre-trained BERT and then undergoes "continual pre-training" on unlabeled data using BLEU/BERTScore as a proxy before final fine-tuning on human ratings. This multi-stage approach helps the model learn the general "shape" of evaluation before specializing.

**Q: How do we avoid "academic pressure" to publish models that don't actually work but score well on biased benchmarks?**
**A:** This is a structural challenge. The field relies on standardized benchmarks because, even if they are wrong, we understand *how* they are wrong. A potential solution is writing highly detailed, specific evaluation rubrics for LLM judges (similar to how professors use TAs) rather than asking for a simple "1–5" score.

**Q: Why is human agreement (67%) lower than LLM-human agreement?**
**A:** Humans have high **variance**—their mood or the time of day can change their rating for the same example. LLMs are extremely consistent (low variance), even if they have a fixed bias, making them more predictable evaluators.
