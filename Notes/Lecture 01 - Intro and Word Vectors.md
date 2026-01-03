## Executive Summary

Lecture 1 of CS224N introduces the fundamental challenge of representing human language in a format computationally accessible to deep learning models. The core objective is to move beyond discrete, symbolic representations—which fail to capture semantic similarity—toward high-dimensional "word vectors" learned through distributional semantics. By the end of the session, the course establishes the mathematical framework for **Word2vec**, specifically the Skip-gram model, and derives the gradients necessary for optimizing these representations.

## Detailed Technical Narrative: From Symbols to Vectors

### 1. The Problem of Word Meaning

Professor Manning begins by defining meaning as a pairing between a **signifier** (symbol) and the **signified** (idea or thing), a concept known as **denotational semantics**.

Historically, NLP relied on taxonomic resources like **WordNet**. While useful for finding synonyms and hypernyms, WordNet has critical failures:

* **Missing Nuance:** It lists "proficient" as a synonym for "good," though they are not interchangeable in all contexts.
* **Subjectivity and Stagnation:** It requires manual labor to update and cannot capture evolving slang or new word meanings.
* **Discrete Symbols:** In traditional NLP, words are treated as "localist" representations using **one-hot vectors**.

> The Orthogonality Problem: For any two distinct words $w_i$ and $w_j$ represented as one-hot vectors, their dot product is zero ($w_i^T w_j = 0$). There is no natural notion of similarity; "hotel" and "motel" are as mathematically distant as "hotel" and "cat".

### 2. The Distributional Hypothesis

The breakthrough in modern statistical NLP is **distributional semantics**: "A word's meaning is given by the words that frequently appear close-by". As J.R. Firth famously stated in 1957, "You shall know a word by the company it keeps".

Instead of a 500,000-dimensional one-hot vector, we represent words as **dense, high-dimensional vectors** (typically 100–1000 dimensions). These are called **word embeddings** because we are embedding words into a continuous vector space where similarity is measured by the dot product.

### 3. Word2vec: The Skip-gram Framework

**Word2vec** (Mikolov et al. 2013) is a framework for learning these vectors. The **Skip-gram** approach works as follows:

1. Take a large corpus of text.
2. Assign two vectors to every word in a fixed vocabulary: $v_w$ (when it is the center word) and $u_w$ (when it appears in the context).
3. Iterate through each position $t$ in the text, treating the word at $t$ as the center word $c$ and the words within a fixed window $m$ as context words $o$.
4. Adjust the vectors to maximize the probability of context words given the center word.

## Mathematical Formalism

### The Objective Function

We define the **likelihood** as the product of all predicted context probabilities across the entire text. Our goal is to minimize the **average negative log-likelihood**:

$$J(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{-m \le j \le m, j \neq 0} \log P(w_{t+j} | w_t; \theta)$$

### The Prediction Function (Softmax)

To calculate $P(o|c)$, we use the Softmax function, which maps arbitrary scores to a probability distribution:

$$P(o|c) = \frac{\exp(u_o^T v_c)}{\sum_{w \in V} \exp(u_w^T v_c)}$$

* **The dot produc**t $u_o^T v_c$ measures similarity; larger values lead to higher probabilities.
* **Exponentiation** ensures all values are positive.
* **Normalization** over the entire vocabulary $V$ ensures the output sums to 1.

### Gradient Derivation

To optimize $J(\theta)$, we need the gradient $\frac{\partial}{\partial v_c} \log P(o|c)$. The derivation involves decomposing the log of the quotient:

$$\frac{\partial}{\partial v_c} \log \frac{\exp(u_o^T v_c)}{\sum_{w=1}^V \exp(u_w^T v_c)} = \frac{\partial}{\partial v_c} \underbrace{(u_o^T v_c)}_{\text{Part 1}} - \frac{\partial}{\partial v_c} \underbrace{\log \sum_{w=1}^V \exp(u_w^T v_c)}_{\text{Part 2}}$$

1. **Part 1 Derivative:** $\frac{\partial}{\partial v_c} u_o^T v_c = u_o$ (The observed context vector).
2. **Part 2 Derivative (using Chain Rule):** 

$$\frac{1}{\sum_{w=1}^V \exp(u_w^T v_c)} \cdot \sum_{x=1}^V \exp(u_x^T v_c) u_x = \sum_{x=1}^V P(x|c) u_x$$

3. **Final Gradient:**

$$\frac{\partial}{\partial v_c} \log P(o|c) = u_o - \sum_{x=1}^V P(x|c) u_x$$

> **Intuition:** The gradient is the **observed** context vector minus the **expected** context vector (the weighted average of all context vectors based on their current probabilities).

## Code Implementation: Vocabulary and Optimization

### WordNet via NLTK

The slides demonstrate how traditional NLP explored word meanings using the `wordnet` corpus.

```python
from nltk.corpus import wordnet as wn

# Finding synonyms for "good"
for synset in wn.synsets("good"):
    print(f"{synset.pos()}: {', '.join([l.name() for l in synset.lemmas()])}")

# Finding hypernyms for "panda"
panda = wn.synset("panda.n.01")
print(list(panda.closure(lambda s: s.hypernyms())))
```

### Stochastic Gradient Descent (SGD)

Because the full objective $J(\theta)$ is too expensive to compute over billions of windows, we use **SGD**, updating parameters after each sampled window.

```python
while True:
    window = sample_window(corpus)
    theta_grad = evaluate_gradient(J, window, theta)
    theta = theta - alpha * theta_grad

```

## Contextual Enrichment

### Professor's Aside: Language and Cognition

Professor Manning argues that language is not merely a tool for communication, but a **scaffolding for higher-level thought**. While chimpanzees show similar short-term memory and tool-use capabilities, language allowed humans to achieve "ascendency" by sharing knowledge across time and space.

### Analogy: The Babel Fish

Manning compares modern Neural Machine Translation (NMT) to the **Babel Fish** from *The Hitchhiker's Guide to the Galaxy*. Systems like Google Translate have reached a level where simultaneous, nearly universal translation is accessible via a smartphone.

### Key Terms

* **Corpus (plural: Corpora):** A large body of text. Manning notes that "corpy" is incorrect Latin.
* **One-hot Vector:** A vector with one '1' and the rest '0's used to represent discrete symbols.
* **Orthogonal:** Vectors at a 90-degree angle with a dot product of zero, implying no mathematical relationship.
* **Polysemy:** Words with multiple meanings (e.g., "bank" as a river edge vs. financial institution).

## Summary of Q&A

* **Mentor Assignments:** Students can find their own mentors or be assigned one by TAs based on project expertise and workload balancing.
* **Polysemy and Context:** Manning clarifies that this basic Word2vec model learns a **single** vector for each string, which essentially becomes an **average** of all its senses. "Contextual" representations (capturing different meanings of "star" or "bank" based on surrounding words) will be covered later in the course.
* **Hyperparameter Selection:** Word vector dimensionality is chosen empirically; while 300 was common for years, modern massive models often use 1,000 to 2,000 dimensions.