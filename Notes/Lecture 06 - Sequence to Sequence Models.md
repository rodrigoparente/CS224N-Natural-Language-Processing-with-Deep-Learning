## **Executive Summary**

This lecture explores the transition from vanilla Recurrent Neural Networks (RNNs) to more robust architectures, primarily focusing on the Long Short-Term Memory (LSTM) network and its application in Neural Machine Translation (NMT). It rigorously analyzes the mathematical limitations of vanilla RNNs, specifically the vanishing and exploding gradient problems, which impede the learning of long-distance dependencies. The session concludes by introducing the sequence-to-sequence (Seq2Seq) framework, an encoder-decoder paradigm that revolutionized machine translation by enabling end-to-end deep learning for complex language mapping tasks.

## The Gradient Stability Problem in RNNs

### Vanishing and Exploding Gradients

Vanilla RNNs struggle to preserve information over long sequences because the gradient signal used for parameter updates tends to either vanish or explode during backpropagation through time.

As we backpropagate the loss $J^{(i)}(\theta)$ through  steps, the chain rule involves a product of partial derivatives:

$$\frac{\partial J^{(i)}(\theta)}{\partial h^{(j)}} = \frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} \prod_{j < t \le i} \frac{\partial h^{(t)}}{\partial h^{(t-1)}}$$

Under a simplifying linear assumption (where the activation  is the identity), the Jacobian $\frac{\partial h^{(t)}}{\partial h^{(t-1)}}$ becomes the weight matrix $W_h$. The gradient then depends on $W_h^l$. Using an eigenvector basis, the gradient can be expressed as:

$$\frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} W_h^l = \sum_{i=1}^n c_i \lambda_i^l q_i$$

* **Vanishing:** If the largest eigenvalue $\lambda_i < 1$, the gradient signal approaches zero exponentially as  grows.
* **Exploding:** If $\lambda_i > 1$, the gradient grows exponentially, leading to unstable SGD updates.

### Practical Implications

* **The "Professor's Aside":** Manning uses the example of predicting the word "tickets" 20 tokens after it was first mentioned. A vanilla RNN effectively conditions only on the last ~7 tokens.
* **Solution for Exploding Gradients:** **Gradient Clipping**. If If $||\nabla_{\theta} J(\theta)|| [cite_start]\ge \text{threshold}$, scale the gradient down. Manning describes this as a "crude hack" that prevents the model from "walking off to Iowa" (overshooting into bad parameter regions).

## Long Short-Term Memory (LSTM)

The LSTM was designed to provide a "linear pass-through" for information (the cell state), making it significantly easier to preserve long-term context.

### The Mathematical Formalism

At each step $t$, the LSTM maintains a **hidden state** $h^{(t)}$ and a **cell state** $c^{(t)}$. The gate vectors ($f, i, o$) are computed using a sigmoid $\sigma$ to produce probabilities between 0 and 1.

* **Forget Gate:** $f^{(t)} = \sigma(W_f h^{(t-1)} + U_f x^{(t)} + b_f)$ (Controls what to discard from the previous cell state ).
* **Input Gate:** $i^{(t)} = \sigma(W_i h^{(t-1)} + U_i x^{(t)} + b_i)$ (Controls what new information to write to the cell ).
* **Output Gate:** $o^{(t)} = \sigma(W_o h^{(t-1)} + U_o x^{(t)} + b_o)$ (Controls what to transfer to the hidden state ).
* **New Cell Content:** $\tilde{c}^{(t)} = \tanh(W_c h^{(t-1)} + U_c x^{(t)} + b_c)$.
* **Cell State Update:** $c^{(t)} = f^{(t)} \odot c^{(t-1)} + i^{(t)} \odot \tilde{c}^{(t)}$.
* **Hidden State Update:** $h^{(t)} = o^{(t)} \odot \tanh c^{(t)}$.
 
> **The Secret:** The addition operator in the cell state update ($+$) is the key to gradient flow. It allows the gradient to bypass the multiplicative "forgetting" of vanilla RNNs.

## RNN Variants and Deep Architectures

| Architecture | Purpose | Key Detail |
| --- | --- | --- |
| **Bidirectional RNN** | Contextual representation | Concatenates forward $\vec{h}^{(t)}$ and backward $\overleftarrow{h}^{(t)}$ states. Only usable for encoding, not generation. |
| **Multi-layer (Stacked) RNN** | Feature extraction | Hidden states of layer $i$ become inputs to layer $i+1$34. Typically 2–4 layers are best. |
| **Residual (ResNet)** | Gradient flow in deep nets | Adds identity connection $F(x) + x$. |
| **HighwayNet** | Gated residual connections | Uses dynamic gates (inspired by LSTMs) to control skip connections. |

## Neural Machine Translation (NMT)

NMT replaced Statistical Machine Translation (SMT) by framing the task as a single end-to-end optimization problem using a Seq2Seq architecture.

### The Seq2Seq Architecture

1. **Encoder:** An RNN (usually an LSTM) processes the source sentence to produce a final hidden state. This state acts as the "meaning representation" or bottleneck.
2. **Decoder:** A conditional language model that generates the target sentence word-by-word, initialized by the encoder's final state.

### Training vs. Inference

* **Training:** The model is trained to minimize the cross-entropy loss at each decoder step using parallel corpora.
* **Inference (Test Time):** The predicted word at step step $t$ is fed as the input for step $t+1$.

## Code Implementation: LSTM Basics

```python
import torch
import torch.nn as nn

# Parameters: input_size, hidden_size, num_layers
# bidirectional=True for encoding tasks
lstm = nn.LSTM(input_size=128, hidden_size=256, num_layers=2, bidirectional=True)

# Input shape: (seq_len, batch, input_size)
input_seq = torch.randn(10, 3, 128)

# Initial states: (num_layers * num_directions, batch, hidden_size)
h0 = torch.zeros(4, 3, 256)
c0 = torch.zeros(4, 3, 256)

output, (hn, cn) = lstm(input_seq, (h0, c0))
# output: contains all hidden states (seq_len, batch, num_directions * hidden_size)
# hn: final hidden state for each layer/direction
```

## Key Terms

* **Perplexity:** The inverse probability of the corpus, normalized by word count ($exp(J(\theta))$). Lower is better.
* **Hadamard Product ($\odot$):** Element-wise multiplication of vectors.
* **Conditional Language Model:** A model that calculates $P(y|x)$, generating text $y$ based on some input $x$ (e.g., audio, source language).
* **SMT (Statistical MT):** Traditional MT using Bayes Rule: $\text{argmax}_y P(x|y)P(y)$.

## Summary of Q&A

* **On the  in LSTMs:** A student questioned why  is used for the hidden state update. Manning noted that while it keeps values bounded between -1 and 1 (standard for hidden states), the exact reason it works better than other options is partly empirical—it "seemed to work well" for the original authors.
* **NMT vs. Deep Layered Nets:** A student asked why we don't just build layers directly on top of the source. Manning explained that word order varies wildly between languages (e.g., English vs. Chinese), and lengths often don't match, making a sequential "bottleneck" encoder-decoder more flexible.
* **Historical Aside:** The "forget gate" was not in the original 1997 paper; it was added by Gers in 2000. Manning argues it should have been called the "remember gate" because it calculates how much of the past is *retained*.