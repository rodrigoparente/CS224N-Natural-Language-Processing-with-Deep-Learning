## Executive Summary

This lecture explores alternative neural architectures to Recurrent Neural Networks (RNNs) for natural language processing, specifically focusing on Convolutional Neural Networks (CNNs) and Tree Recursive Neural Networks (TreeRNNs). While Transformers currently dominate the field, these architectures provide critical intuition for capturing local n-gram features and the hierarchical, recursive nature of human language. The session culminates in the analysis of specific models like Yoon Kim’s CNN for sentence classification and Recursive Neural Tensor Networks for sentiment analysis.

## Convolutional Neural Networks (CNNs) for NLP

### Intuition and Motivation

CNNs were originally designed for computer vision to provide **translation invariance**, allowing a model to recognize a feature (like a kangaroo) regardless of its position in a frame. In NLP, CNNs serve as **n-gram feature detectors**. Unlike RNNs, which compute representations sequentially and often struggle to capture phrases without prefix context, CNNs compute vectors for every possible word subsequence of a fixed length simultaneously.

### Mathematical Mechanism

A 1D convolution for text involves sliding a **filter** (or kernel) over a sequence of word vectors.

* Given a sentence of word vectors $x_1, x_2, \dots, x_n$ where $x_i \in \mathbb{R}^k$.
* A filter $w \in \mathbb{R}^{hk}$ is applied to a window of $h$ words.
* The feature $c_i$ for a window $x_{i:i+h-1}$ is computed as:

$$c_i = f(w^T x_{i:i+h-1} + b)$$

where $f$ is a non-linearity (e.g., ReLU or Sigmoid) and $b$ is a bias term.

### Padding and Pooling

* **Padding:** To maintain the output size or capture edge words, "zero padding" is used. **Wide convolution** uses $h-1$ padding to ensure every word is processed by the filter multiple times.
* **Max-over-time Pooling:** This captures the most important activation (the maximum value) from a feature map, effectively determining if a specific feature fired *anywhere* in the sentence.
* **Average Pooling:** Occasionally used to measure the "average quality" of a text (e.g., overall casualness), though max-pooling is generally more effective for feature detection.

### PyTorch Implementation

```python
import torch
import torch.nn as nn

# [cite_start]Basic 1D Convolution setup [cite: 1588-1596]
batch_size, word_embed_size, seq_len = 16, 4, 7
input_tensor = torch.randn(batch_size, word_embed_size, seq_len)

# out_channels = number of filters; kernel_size = n-gram size
conv1 = nn.Conv1d(in_channels=word_embed_size, out_channels=3, kernel_size=3, padding=1)
hidden1 = conv1(input_tensor)

# Max pooling over the sequence dimension (dim=2)
hidden2 = torch.max(hidden1, dim=2) 
```

## Landmark CNN Architectures

### Yoon Kim (2014): Sentence Classification

This model utilized a single convolutional layer with multiple filter sizes (e.g., 3, 4, and 5) to capture different n-gram lengths.

> **Professor's Aside: The Fine-Tuning Pitfall**
> Professor Manning highlights a critical issue when fine-tuning word vectors on small datasets: frequent words in the training set move to specialized "sentiment" locations in the vector space, while infrequent synonyms (not in the training set) remain in their original positions. This ruins semantic relationships—for example, "tedious" might become "negative" while its synonym "plodding" remains "neutral," or even ends up on the "positive" side of a boundary.
> **Solution:** Kim utilized **multi-channel** inputs—one set of "static" word vectors and one set of "non-static" (fine-tuned) vectors—to get the best of both worlds.

### Conneau et al. (2017): VD-CNN

Inspired by VGGnet and ResNet in vision, this **Very Deep CNN** operates at the **character level**. It uses up to 29 layers of convolutions and local pooling to build representations of "multi-character units" without pre-trained word vectors.

## Tree Recursive Neural Networks (TreeRNNs)

### Motivation: The Structure of Language

Human language is inherently hierarchical and recursive. A noun phrase can contain another noun phrase infinitely (e.g., "The person next to the man from the company..."). TreeRNNs apply the **Principle of Compositionality**: the meaning of a complex expression is determined by the meanings of its constituent parts and the rules used to combine them.

### Recursive Neural Tensor Network (RNTN)

RNTNs were developed to allow for more complex interactions between child nodes than a simple linear layer.

* **Interaction:** It allows child vectors to interact **multiplicatively** through a tensor.
* **Formula:**

$$p = f\left(\begin{bmatrix} c_1 \\ c_2 \end{bmatrix}^T V^{[1:d]} \begin{bmatrix} c_1 \\ c_2 \end{bmatrix} + W \begin{bmatrix} c_1 \\ c_2 \end{bmatrix}\right)$$

where $V$ is a 3D tensor and $W$ is the weight matrix.

### Key Achievement: Sentiment Negation

Standard models (and even Transformers, sometimes) struggle with negation. RNTNs, trained on the **Stanford Sentiment Treebank** (which labels every node in a parse tree), can correctly identify that negating a negative (e.g., "not dull") results in a positive shift, whereas earlier models only saw "not" as a negative word that made everything more negative.

## Key Terms sidebar

* **Translation Invariance:** The property where a model can recognize a pattern regardless of where it appears in the input.
* **Stretching/Stride:** The distance the filter moves at each step. Stride > 1 reduces output size and overlap.
* **Dilation:** Spacing out the elements of a filter to see a larger range of the input without increasing parameters.
* **Constituency Tree:** A tree structure representing the hierarchical syntax of a sentence.
* **Compositionality:** The concept that the meaning of a whole is derived from the meaning of its parts.

## Summary of QA & Comparison Toolkit

| Architecture | Best For | Pros | Cons |
| --- | --- | --- | --- |
| **CNNs** | Classification | Fast, parallelizable, local context. | Hard to capture long-distance dependencies. |
| **RNNs** | Sequence Tagging | Cognitively plausible (reading L to R). | Slow, sequential, vanishing gradients. |
| **TreeRNNs** | Structural Semantics | Captures hierarchical structure and negation. | Slow, requires a parser/fixed tree structure. |
| **Transformers** | General NLP | State-of-the-art, global attention. | Computationally expensive for very long sequences. |

**Final Remark:** While Transformers are the "best thing since sliced bread" for NLP, Professor Manning suggests that combining their flexibility with the tree-structured semantic precision of TreeRNNs remains an open area of interest.