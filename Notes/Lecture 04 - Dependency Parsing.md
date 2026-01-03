## Executive Summary

This lecture explores the syntactic structure of human language, shifting from constituency-based (phrase structure) representations to dependency grammar. It examines the pervasive nature of syntactic ambiguity in natural language and how dependency structures provide a robust framework for resolving these ambiguities to aid semantic interpretation. Finally, the session details the evolution of dependency parsers from traditional symbolic systems to modern neural architectures, specifically focusing on transition-based and graph-based models.

## Two Views of Linguistic Structure

Linguists typically represent the structure of sentences through two primary lenses:

### Constituency Grammar (Phrase Structure)

Constituency grammar uses **Context-Free Grammars (CFGs)** to organize words into nested constituents.

* **Starting Unit:** Individual words (e.g., nouns, determiners, adjectives) .
* **Phrases:** Words combine into larger units like Noun Phrases (NP) and Prepositional Phrases (PP) .
* **Recursion:** Phrases can contain other phrases, allowing for infinite complexity (e.g., "The cuddly cat [NP] by the door [PP]").

### Dependency Grammar

Dependency syntax posits that structure consists of binary, asymmetric relations ("arrows") between lexical items.

* **Head & Dependent:** An arrow connects a **head** (governor) to its **dependent** (modifier/argument).
* **Labels:** Arrows are often typed with grammatical relations like `nsubj` (subject), `obj` (object), or `det` (determiner) .
* **Tree Structure:** Usually, dependencies form a connected, acyclic graph with a single root node.

## Ambiguity: The Core Challenge

Sentence structure is essential for communication because it resolves ambiguity. Human language is **globally ambiguous**, relying on context and world knowledge for interpretation.

### Key Types of Ambiguity

| Ambiguity Type | Example Sentence | Explanation |
| --- | --- | --- |
| **PP Attachment** | "Scientists count whales from space" | Does "from space" modify the counting (verb) or the whales (noun)? |
| **Coordination Scope** | "Shuttle veteran and longtime NASA executive Fred Gregory" | Is this one person with two titles, or two separate people? |
| **VP Attachment** | "Mutilated body washes up on Rio beach to be used for Olympics" | Does "to be used" modify the beach or the body? |

> **Professor's Aside:** The number of possible parses for a sentence with  prepositional phrases follows the **Catalan numbers**, growing exponentially. For four PPs, there are 13 possible readings; for five, there are 42.

## Transition-Based Dependency Parsing

Transition-based parsing (or "deterministic parsing") treats the parsing process as a sequence of actions.

### The Arc-Standard Algorithm

The parser maintains a **Stack** ($\sigma$) starting with `[ROOT]`, a **Buffer** ($\beta$) containing the input words, and a set of **Arcs** ($A$).

1. **Shift:** Move the front word of the buffer onto the stack.
2. **Left-Arc:** Create a dependency $w_j \rightarrow w_i$ where $w_j$ is the top of the stack and $w_i$ is the element below it. Pop $w_i$.
3. **Right-Arc:** Create a dependency $w_i \rightarrow w_j$ where $w_i$ is below the top and $w_j$ is the top. Pop $w_j$.

### Projectivity

A parse is **projective** if there are no crossing dependency arcs when words are laid out linearly. While most English structure is projective, certain constructions (like long-distance WH-movement) require **non-projective** dependencies .

## Neural Dependency Parsing

The first simple and successful neural dependency parser was introduced by **Chen & Manning (2014)**.

### Why Neural?

Traditional parsers used millions of sparse indicator features, which were expensive to compute and often incomplete . Neural models benefit from:

* **Distributed Representations:** Dense vectors for words, POS tags, and labels .
* **Non-linear Classifiers:** Neural networks can learn complex decision boundaries that linear models (SVMs, Logistic Regression) cannot.

### Mathematical Formalism

The model extracts features from the current configuration (top stack/buffer words) and concatenates their embeddings into an input vector $x$.

**Hidden Layer:**

$$h = \text{ReLU}(Wx + b_1)$$

**Output Layer (Softmax):**

$$y = \text{softmax}(Uh + b_2)$$

The output is a probability distribution over the possible transitions (Shift, Left-Arc, Right-Arc).

## Code Implementation: Parsing State

In Assignment 2, you implement the logic for a transition-based parser. Below is a conceptual representation of the configuration update:

```python
import torch

class ParserState:
    def __init__(self, sentence):
        self.stack = ["ROOT"]
        self.buffer = sentence.split()
        self.arcs = []

    def apply_transition(self, transition):
        if transition == "SHIFT":
            self.stack.append(self.buffer.pop(0))
        elif transition == "LEFT-ARC":
            dependent = self.stack.pop(-2)
            self.arcs.append((self.stack[-1], dependent))
        elif transition == "RIGHT-ARC":
            dependent = self.stack.pop(-1)
            self.arcs.append((self.stack[-1], dependent))
```

## Key Terms

* **Bilexical Affinities:** The plausibility of a dependency based on the two words involved.
* **UAS (Unlabeled Attachment Score):** The percentage of correct head assignments.
* **LAS (Labeled Attachment Score):** The percentage of correct head assignments AND labels.
* **Valency:** The number and side of arguments a head typically takes .
* **Treebank:** A collection of sentences hand-annotated with syntactic structure (e.g., Universal Dependencies) .

## Summary of Q&A

**Q: What is the head of a sentence without a verb (e.g., "Easy as pie")?**
**A:** Dependency grammar varies, but in Universal Dependencies, the predicate adjective ("easy") would be the head .

**Q: Is the auxiliary verb "is" always the head?**
**A:** This is a point of linguistic debate. Universal Dependencies often treats the content word as the head rather than the auxiliary.

**Q: Why use `ROOT`?**
**A:** It ensures every word has exactly one head and that the entire sentence is connected into a single tree structure.
