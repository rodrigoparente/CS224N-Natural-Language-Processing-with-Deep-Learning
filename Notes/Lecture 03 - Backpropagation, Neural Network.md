## Executive Summary

This lecture establishes the mathematical and algorithmic foundations of training neural networks, focusing on manual matrix calculus and the backpropagation algorithm. It transitions from the conceptual "cascades of logistic regressions" to vectorized computations, emphasizing the "shape convention" used in modern deep learning frameworks. Ultimately, the goal is to understand how automated differentiation libraries like PyTorch optimize complex non-linear functions by efficiently applying the chain rule across computation graphs.

## Neural Network Architecture & Matrix Notation

### The Multi-layer Perceptron (MLP)

A neural network is a composition of functions where intermediate levels learn representations useful for downstream tasks. For a single layer, the computation is:

* **Linear Transform**: $z = Wx + b$.
* **Non-linear Activation**: $a = f(z)$.
* **Scoring (for NER Example)**: $s = u^T h$, where  is the hidden layer output.

### The "Professor's Aside": Self-Organization

Professor Manning highlights that unlike traditional statistics where a human defines features, neural networks use "self-organization". The "stuff in the middle" learns what inputs will be most helpful for the final output through gradient-based updates.

## Activation Functions: Non-linearities

Without non-linearities, deep networks collapse into a single linear transform ($W_1 W_2 x = Wx$), gaining no representational power regardless of depth.

### 2.1 Historical vs. Modern Functions

| Function | Formula | Characteristics |
| --- | --- | --- |
| **Sigmoid (Logistic)** | $f(z) = \frac{1}{1 + e^{-z}}$ | Maps to $(0, 1)$; still used for probabilities.|
| **tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | Rescaled sigmoid: $2 \cdot \text{logistic}(2z) - 1$.|
| **ReLU** | $\text{ReLU}(z) = \max(z, 0)$ | Modern default; trains quickly with good gradient backflow.|
| **GELU / Swish** | $x \cdot \sigma(x)$ | Used in Transformers (BERT, RoBERTa) to avoid "dead" ReLU zones.|

> **Analogy**: Gradient-based learning is like **skiing during spring break**. You look for where the slope is steepest to descend (optimize) quickly. Threshold units (1940s) failed because they had no slope—nowhere to "ski".

## Matrix Calculus: Gradients by Hand

### The Jacobian Matrix

The **Jacobian** $\frac{\partial f}{\partial x}$ is an $m \times n$ matrix of partial derivatives for a function with  inputs and  outputs:

$$\left(\frac{\partial f}{\partial x}\right)_{ij} = \frac{\partial f_i}{\partial x_j}$$

### Key Jacobian Derivations

* **Elementwise Activation**: $\frac{\partial h}{\partial z} = \text{diag}(f'(z))$.
* **Linear Layer (wrt $x$)**: $\frac{\partial}{\partial x}(Wx + b) = W$.
* **Bias (wrt $b$)**: $\frac{\partial}{\partial b}(Wx + b) = I$ (Identity matrix).

### Shape Convention vs. Pure Math

* **Jacobian Form**: Mathematically consistent for the chain rule.
* **Shape Convention**: Gradients must match the shape of their parameters to facilitate SGD updates ($\theta^{new} = \theta^{old} - \alpha \nabla_{\theta} J$).
* **Example**: For $s = u^T h$, the Jacobian is $u^T$, but the shape convention gradient is $u$.

## The Backpropagation Algorithm

Backpropagation is simply the **multivariate chain rule** combined with **caching intermediate results** to avoid redundant computation.

### The Forward Pass

Inputs are passed through a Directed Acyclic Graph (DAG) in **topological order** to compute the final loss.

### The Backward Pass

Gradients are propagated in reverse topological order.

* **Fundamental Equation**: $\text{[downstream gradient]} = \text{[upstream gradient]} \times \text{[local gradient]}$.
* **Hadamard Product ($\circ$)**: For elementwise operations, we use the Hadamard product (elementwise multiplication).

### Node Intuitions

* **"+" Gate**: Distributes the upstream gradient to all branches.
* **"max" Gate**: Routes the gradient to the higher input only; other branches receive zero.
* **"*" Gate**: Switches the gradient by multiplying the upstream signal with the opposite input value.

## Code Implementation: The Gate API

Modern frameworks require developers to implement a `forward` and `backward` method for new layers.

```python
class MultiplyGate:
    def forward(self, x, y):
        self.x = x # Cache for backward pass
        self.y = y
        return x * y

    def backward(self, dz):
        # Local gradients: dz/dx = y, dz/dy = x
        dx = self.y * dz 
        dy = self.x * dz
        return [dx, dy]
```

## Key Terms

* **Tensor**: A generalization of scalars, vectors, and matrices to higher dimensions.
* **Upstream Gradient ($\delta$)**: Also called the "error signal," representing the derivative of the loss with respect to a node's output.
* **Numeric Gradient Checking**: Estimating slopes using $\frac{f(x+h) - f(x-h)}{2h}$ to verify calculus implementation.
* **Automatic Differentiation**: The ability of a framework to infer the full backward pass from a symbolic forward pass.

## Summary of Q&A

* **Why do math by hand?** Students asked why manual calculus is necessary when PyTorch exists. Manning explains that while "high school students" can now do DL, technical mastery is required to debug **exploding and vanishing gradients**.
* **Computational Complexity**: Done correctly, backpropagation has the same  complexity as the forward pass.
* **Two-Sided Estimates**: For numeric checking, always use two-sided ($x+h, x-h$) rather than one-sided ($x, x+h$) estimates for stability.
