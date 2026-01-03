## Executive Summary

Lecture 8 explores the shift from recurrent neural networks (RNNs) to the Transformer architecture, which now serves as the foundation for modern NLP and various other AI fields. By replacing recurrence with self-attention, the model overcomes traditional limitations such as linear interaction distance and poor parallelizability during training. The technical narrative details the construction of the Transformer's encoder-decoder structure, emphasizing mechanisms like multi-head attention, positional encodings, and architectural "tricks" that facilitate the training of deep networks.

## Motivation: Why Move Beyond Recurrence?

The transition to Transformers was driven by three primary desiderata: minimizing computational complexity per layer, minimizing path length between word pairs, and maximizing parallelizability.

* **Linear Interaction Distance:** In RNNs, information must pass through $O(n)$ steps for distant words to interact, making it difficult to learn long-range dependencies due to vanishing gradients.
* **Sequential Bottleneck:** RNN hidden states $h_t$ cannot be computed before $h_{t-1}$, preventing GPUs from fully parallelizing the forward and backward passes.
* **The "Professor's Aside" on Locality:** The professor notes that while linear locality is a useful heuristic—nearby words like "tasty pizza" are often related—it is not the "right way" to think about sentences because linguistic dependencies (e.g., "The **chef** who... **was**") often bypass linear proximity.

## Understanding the Self-Attention Mechanism

Self-attention treats each word’s representation as a Query ($Q$) to access information from a set of Keys ($K$) and Values ($V$).

### The "Fuzzy Hashtable" Analogy

The professor describes attention as a soft lookup table. Unlike a standard Python dictionary where a query matches exactly one key, in self-attention, the query matches all keys "softly" via a similarity score, returning a weighted sum of the values.

### Mathematical Recipe

For a sequence of words $x_1, \dots, x_n$ with embeddings $X \in \mathbb{R}^{n \times d}$:

1. Project inputs to Query, Key, and Value spaces using learnable weights $W^Q, W^K, W^V \in \mathbb{R}^{d \times d}$:

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

2. **Compute Attention Scores** via dot product: $E = QK^T$.

3. **Normalize** scores with Softmax to get the attention matrix $A$:

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}$$

4. **Weighted Sum** of values: $\text{Output} = AV$.

## The Transformer Encoder: Technical Architecture

The Transformer Encoder stacks multiple layers, each containing a self-attention block followed by a position-wise feed-forward network.

### Scaled Dot-Product Attention

To prevent the dot product from reaching extreme values in high dimensions (which would cause the softmax gradient to vanish), the scores are scaled by $\frac{1}{\sqrt{d_k}}$:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### Architectural "Tricks" for Deep Networks

1. **Residual Connections:** To help the network learn identity functions and prevent "forgetting" across many layers, the input is added to the output: $x_l = F(x_{l-1}) + x_{l-1}$.

2. **Layer Normalization:** Reduces internal covariate shift by normalizing to zero mean and unit variance within each layer.

$$\mu^l = \frac{1}{H}\sum_{i=1}^H a_i^l, \quad \sigma^l = \sqrt{\frac{1}{H}\sum_{i=1}^H (a_i^l - \mu^l)^2}, \quad x^{l'} = \frac{x^l - \mu^l}{\sigma^l + \epsilon}$$

### Positional Encodings: Solving the "Set" Problem

**Professor's Aside:** "Man eats small dinosaur." Without positional information, a Transformer would treat this the same as "Dinosaur eats small man" because self-attention is permutation-invariant.

* **Sinusoidal Encodings:** The original paper uses fixed sine and cosine functions of different frequencies to encode position.
* **Learned Encodings:** Modern models often learn a position matrix $P \in \mathbb{R}^{n \times d}$, which is added directly to the input embeddings.

### Multi-Head Attention

Instead of one attention function, the model uses $h$ "heads" in parallel, allowing it to attend to different parts of the sentence for different reasons (e.g., one head for syntax, another for coreference).

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$

## The Transformer Decoder & Cross-Attention

The decoder is similar to the encoder but includes two key differences:

1. **Masked Self-Attention:** To prevent "cheating" during training, the model is masked so it can only attend to past tokens. Scores for future words are set to $-\infty$ before the softmax.
2. **Encoder-Decoder Cross-Attention:** The decoder uses its own representations as **Queries** and takes **Keys** and **Values** from the encoder’s final output, acting as a "memory" of the source sentence.

## Implementation (PyTorch Snippet)

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    # Compute dot products and scale
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k))
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9) # Masking for Decoder
        
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, V)
```

## Vocabulary & Definitions Sidebar

* **Linear Interaction Distance:** The number of steps information must travel between two tokens in a sequence.
* **Self-Attention:** An attention mechanism relating different positions of a single sequence to compute a representation of the same sequence.
* **Permutation Invariance:** A property where the order of inputs does not change the resulting set of outputs (unless positional info is added).
* **Residual Connection:** A shortcut that skips one or more layers, adding the input of a block to its output.
* **Auto-regressive:** A model that predicts the next component in a sequence based on previous ones.

## Summary of Q&A Insights

* **Q: Does attention solve linear interaction in RNNs?**
* **A:** While attention *added* to RNNs helps, the recurrence itself still causes a sequential bottleneck. The Transformer's goal is to remove the recurrence entirely to enable full parallelization.
* **Q: How do we know the learned position matrix  actually represents position?**
* **A:** Because the index is the *only* thing that correlates with that matrix across every training example. It is the only signal that remains constant at a specific index regardless of the word.
* **Q: Why use masking in Machine Translation?**
* **A:** During training, we give the decoder the whole target sentence for efficiency (Parallel Training). Masking ensures the model doesn't "look ahead" at the word it's trying to predict.

## External Reference

**"Attention Is All You Need" (Vaswani et al., 2017):** This seminal paper introduced the Transformer architecture, demonstrating that recurrence and convolutions are not necessary for state-of-the-art translation results. It significantly reduced training time and established the "Scaling Laws" observed in modern LLMs.