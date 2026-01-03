## Executive Summary

This lecture concludes the foundational theory of word vectors by introducing **Stochastic Gradient Descent (SGD)** as the primary optimization engine for neural models. It explores the synergy between count-based methods (SVD) and predictive models, culminating in the **GloVe** algorithm which leverages ratios of co-occurrence probabilities to encode semantic meaning. Finally, the course transitions into **Neural Classification**, demonstrating how multi-layer networks and non-linearities overcome the limitations of linear decision boundaries in tasks like Named Entity Recognition (NER).

## 1. Optimization: From Gradient Descent to SGD

While **Gradient Descent (GD)** provides the basic framework for minimizing a cost function $J(\theta)$, it is computationally infeasible for large-scale NLP corpora.

### Gradient Descent Equation

$$\theta^{new} = \theta^{old} - \alpha \nabla_{\theta} J(\theta)$$

* $\alpha$: The The learning rate or step size.
* **Intuition**: Professor Manning notes that while we assume convexity for simplicity in diagrams , neural network objectives are non-convex; however, "life turns out to be okay" in practice.

### Stochastic Gradient Descent (SGD)

The "billions of windows" in a corpus make standard GD too slow. SGD solves this by sampling small subsets of data—**mini-batches**—to compute a "noisy" estimate of the gradient.

* **The "Jiggle" Factor**: Manning highlights a counter-intuitive insight: the noise in SGD actually helps neural networks perform better by providing "jiggle" that allows the model to escape poor local minima.

## 2. Global Vectors (GloVe): Bridging Count and Prediction

The lecture critiques Word2vec for ignoring the global statistics of the corpus. Conversely, classic count-based methods like **Singular Value Decomposition (SVD)** on co-occurrence matrices often fail unless counts are heavily pre-processed (e.g., logging frequencies).

### The GloVe Insight

GloVe posits that **ratios of co-occurrence probabilities** are the key to encoding meaning14141414.
As seen in the comparison between ice and steam, the ratio $P(x|\text{ice})/P(x|\text{steam})$ is large for $x=\text{solid}$ and small for $x=\text{gas}$, effectively isolating the physical state as a linear dimension in vector space.

### The Log-Bilinear Model

GloVe optimizes the following objective function:

$$J = \sum_{i,j=1}^{V} f(X_{ij}) (w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij})^2$$

* $f(X_{ij})$: A weighting function to prevent rare or overly frequent words from dominating the loss.
* **Result**: This model captures semantic patterns, such as "doer of event" (e.g., *drive*  *driver*), as linear components.

## 3. Word Senses and Polysemy

Most words exhibit **polysemy** (multiple meanings). Professor Manning uses the word **"pike"** as a prime example, which can mean a fish, a weapon, a road, or a diving position.

### Linear Superposition

Standard word embeddings represent a word as a weighted sum (superposition) of its different senses based on their relative frequency $f$:

$$v_{pike} = \sum_{i} \alpha_i v_{pike_i}, \text{ where } \alpha_i = \frac{f_i}{\sum f}$$

* **Sparse Coding**: Surprisingly, sense vectors can be reconstructed from this superposition using sparse coding theory, provided the senses are relatively common.

## 4. Introducing Neural Classifiers

Traditional softmax classifiers provide only **linear decision boundaries**, which limit their ability to separate complex data clusters.

### The Window Classification Task (NER)

To classify a word (e.g., "Paris"), we look at it in context by concatenating word vectors in a fixed window.

$$x_{window} = [x_{w_{t-2}}, x_{w_{t-1}}, x_{w_t}, x_{w_{t+1}}, x_{w_{t+2}}] \in \mathbb{R}^{5d}$$

* **The Embedding Layer**: We learn both the classifier weights $W$ and the distributed representations $x$.

### Why Non-linearities are Essential

A deep network without non-linearities (like Sigmoid, ReLU, or Tanh) is mathematically equivalent to a single linear transformation: $W_2(W_1 x) = Wx$. Non-linearities allow the network to perform **function approximation**, enabling it to learn complex, non-linear boundaries.

## Vocabulary & Key Terms

* $\alpha$ (Learning Rate): Step size in optimization; typically very small ($10^{-3}$).
* **Intrinsic Evaluation**: Testing on subtasks (e.g., analogies) that are fast to compute but don't guarantee downstream success.
* **Extrinsic Evaluation**: Testing on real-world tasks (e.g., NER) which takes longer but proves utility.
* **Sigmoid/Logistic Function:** An s-shaped function $\sigma(z) = \frac{1}{1+e^{-z}}$ mapping real numbers to $[0, 1]$.
* **Mini-batch**: A subset of training data (e.g., 32 samples) used for a single update in SGD.

## Code Implementation: PyTorch Snippets

### Cross Entropy Loss

In PyTorch, the negative log probability of the true class is handled by `CrossEntropyLoss`. This is standard for supervised training.

```python
import torch
import torch.nn as nn

# Assuming target is the index of the correct class (one-hot implicitly)
criterion = nn.CrossEntropyLoss()
# model_output: raw scores (logits), target: class index
loss = criterion(model_output, target)
```

### Simple Neural Unit

A single "neuron" or binary logistic unit:

```python
def neural_unit(x, W, b, activation_fn):
    # z = Wx + b (linear transform)
    z = torch.matmul(W, x) + b
    # a = f(z) (non-linear activation)
    return activation_fn(z)

```

## Summary of Q&A

* **On Two Vectors**: A student asked why Word2vec uses $u$ (outside) and $v$ (center)34. Manning explained it simplifies the math by avoiding quadratic terms ($x^2$) during normalization.
* **Vector Differences**: A student asked if subtracting vectors (e.g., $King - Man$) truly captures a "ruler" relationship. Manning confirmed that the difference vector effectively isolates that semantic component, which can then be applied to other words (like *Woman*) to find *Queen*.