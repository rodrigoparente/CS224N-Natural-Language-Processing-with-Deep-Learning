## Executive Summary

This lecture bridges the gap between fixed-window neural models and Recurrent Neural Networks (RNNs), emphasizing the latter's ability to process variable-length sequential data through parameter sharing. The narrative explores the evolution of Language Modeling (LM) from statistical n-grams to neural architectures, detailing the mathematical foundations of Backpropagation Through Time (BPTT) and Teacher Forcing. Finally, it addresses critical training pathologies—namely vanishing and exploding gradients—positioning gated architectures like LSTMs as the necessary next step in NLP evolution.

## Foundations of Neural Optimization

Before diving into sequential models, the lecture establishes modern best practices for training deep networks, noting that while backpropagation was popularized in the 1980s, deep multi-layer networks were considered too difficult to train until the mid-2000s.

### Regularization and Generalization

* **The Paradigm Shift:** Classically, regularization was intended to prevent overfitting (where test error rises as training error falls). Professor Manning notes that modern deep learning practitioners no longer view overfitting as a primary failure mode; instead, huge models are often trained to near-zero training loss, relying on regularization to ensure they generalize well to new data.
* **Dropout:** A strong, feature-dependent regularizer where, during training, each neuron's input is randomly set to $0$ with probability $p$ (typically $p=0.5$).
    * **Intuition:** This prevents **feature co-adaptation**; a model cannot rely on a specific combination of features if some are randomly missing, forcing it to learn more robust representations.
    * **Implementation:** At test time, weights are multiplied by $(1-p)$ to account for the increased number of active neurons.

### Parameter Initialization & Optimizers

* **Initialization:** Weights must be initialized to small random values (e.g., Xavier initialization) to avoid **symmetries** that prevent specialized learning. Biases are typically initialized to zero.
* **Adaptive Optimizers:** While Stochastic Gradient Descent (SGD) is functional, adaptive methods like **Adam** (which accumulates gradient scales for each parameter) provide safety margins and are less sensitive to hyperparameter tuning.

## Language Modeling (LM): From N-grams to Neural

Language Modeling is the task of predicting the next word $x^{(t+1)}$ given a sequence $x^{(1)}, \dots, x^{(t)}$.

### Statistical N-grams

Traditional models rely on the **n-th order Markov assumption**, where the next word depends only on the preceding $n-1$ words:

$$P(x^{(t+1)} | x^{(t)}, \dots, x^{(1)}) \approx \frac{\text{count}(x^{(t-n+2)}, \dots, x^{(t)}, x^{(t+1)})}{\text{count}(x^{(t-n+2)}, \dots, x^{(t)})}$$

**Limitations:**

1. **Sparsity:** If an n-gram never appeared in the training data, its probability is $0$. This is mitigated by **Smoothing** (adding a small  to counts) or **Backoff** (reverting to $n-1$ grams).
2. **Storage:** Model size grows exponentially with $n$, typically capping $n$ at 5 in practice.

### Fixed-Window Neural LMs

Proposed by Bengio et al. (2003), this model concatenates word embeddings within a fixed window to predict the next word. While it solves the sparsity problem, it still suffers from a restricted window and lack of symmetry—the same word in different positions is multiplied by different weights in the first layer.

## Recurrent Neural Networks (RNNs)

RNNs solve the fixed-window problem by applying the same weights $W$ repeatedly across any length of input.

### Mathematical Framework

At each time step $t$, the hidden state $h^{(t)}$ is updated:

$$h^{(t)} = \sigma(W_h h^{(t-1)} + W_e e^{(t)} + b_1)$$

Where:

* $e^{(t)} = E x^{(t)}$ is the word embedding at step $t$.
* $\sigma$ is a non-linearity, traditionally $\text{tanh}$.
* The output distribution is $\hat{y}^{(t)} = \text{softmax}(U h^{(t)} + b_2) \in \mathbb{R}^{|V|}$.

### Training and Teacher Forcing

RNN-LMs are trained using the **Cross-Entropy Loss**:

$$J^{(t)}(\theta) = -\log \hat{y}_{x_{t+1}}^{(t)}$$

**Teacher Forcing** is the practice of using the "true" next word from the corpus as the input for the next time step during training, rather than the model's own (potentially incorrect) prediction.

### Backpropagation Through Time (BPTT)

The gradient of the loss with respect to the repeated weight matrix $W_h$ is the sum of the gradients at each time step it appears:

$$\frac{\partial J^{(t)}}{\partial W_h} = \sum_{i=1}^{t} \frac{\partial J^{(t)}}{\partial W_h} \bigg|_{(i)}$$

In practice, BPTT is often **truncated** (e.g., after 20-100 steps) for computational efficiency.

## Code Implementation: Simple RNN Cell

The following mirrors the logic of an RNN update in a deep learning framework like PyTorch.

```python
import torch
import torch.nn as nn

class VanillaRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Weight matrices from slides: W_h (hidden-to-hidden) and W_e (input-to-hidden)
        self.W_e = nn.Linear(embed_dim, hidden_dim)
        self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.activation = nn.Tanh()
        self.U = nn.Linear(hidden_dim, vocab_size) # Output projection

    def forward(self, x, h_prev):
        # x: current word index, h_prev: previous hidden state
        e_t = self.embedding(x)
        # Hidden state update: h(t) = sigmoid(W_h * h(t-1) + W_e * e(t) + b)
        h_t = self.activation(self.W_e(e_t) + self.W_h(h_prev))
        # Output: logit for softmax
        logits = self.U(h_t)
        return logits, h_t
```

## Training Pathologies: Vanishing and Exploding Gradients

The professor highlights that while RNNs are theoretically capable of modeling long-term dependencies, they struggle in practice due to gradient issues.

### Vanishing Gradients

As the error signal backpropagates through time, it is multiplied by $W_h$ repeatedly. If the eigenvalues of $W_h$ are small ($<1$), the gradient vanishes exponentially.

* **Consequence:** The model weights are only updated based on near effects, losing the ability to learn dependencies spanning more than a few steps (e.g., matching a subject and verb separated by a long clause).

### Exploding Gradients

Conversely, if the gradient becomes too large, the SGD update step overshoots, reaching a "bad parameter configuration" or resulting in `Inf`/`NaN`.

* **Solution: Gradient Clipping.** If the norm of the gradient exceeds a threshold, it is scaled down. Manning notes this is an "easy" fix compared to vanishing gradients.

## Contextual Enrichment & Professor's Asides

* **Historical Slog:** Professor Manning notes the field was "stuck" for 15 years (roughly 1990–2005) because deep networks simply wouldn't work, leading many to abandon the field until the 2006 "resurgence".
* **Paint Colors:** To demonstrate character-level RNNs, Manning shows a model trained on paint names, producing absurdly plausible entries like "Golder Craam" and "Stoner Blue".
* **The Iowa Analogy:** Explaining exploding gradients, he quips: "You think you've found a hill to climb, but suddenly you're in Iowa" (referring to the state's extreme flatness, implying you've been flung far from your optimization target).

## Key Terms

* **Markov Assumption:** The simplifying assumption that the future depends only on a limited window of the past.
* **Perplexity:** The standard evaluation for LMs; it is the inverse probability of the corpus, normalized by word count. $PP = \exp(J(\theta))$.
* **Teacher Forcing** | Training a model by providing the ground truth input at each step rather than its own previous output.
* **BPTT** | Backpropagation Through Time; the algorithm used to calculate gradients in recurrent architectures.
* **Gradient Clipping** | A technique to prevent exploding gradients by capping the gradient norm.

## Summary of Q&A

**Student Question:** Does training on truncated segments impose a limit on the model's ability to produce coherent long-form text? 

**Professor's Answer:** Yes. While RNNs theoretically have "infinite" memory, truncated BPTT means the model effectively makes a Markov assumption based on the segment length (e.g., 100 words). This is why modern LLMs use much larger context windows (thousands of words) to maintain long-term coherence.
