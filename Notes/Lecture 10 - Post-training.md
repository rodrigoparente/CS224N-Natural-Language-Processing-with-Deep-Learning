## Executive Summary

This lecture explores the critical "post-training" phase required to transform raw, next-token-predicting base models into helpful, instruction-following assistants like ChatGPT. Students are introduced to the progression from in-context learning emergent from scale to explicit alignment techniques like Instruction Fine-Tuning (IFT) and Reinforcement Learning from Human Feedback (RLHF). The session concludes with a technical deep dive into Direct Preference Optimization (DPO), a modern, simpler alternative to the complex RLHF pipeline currently dominating the open-source LLM landscape.

## Detailed Technical Narrative

### I. The Foundation: The Blessings of Scale

The lecture begins by highlighting the massive increase in compute (exceeding $10^{26}$ FLOPs) and data (reaching 15 trillion tokens for models like Llama 3) used during pre-training.

* **World Models:** Pre-training isn't just about syntax or trivia; it allows models to form rudimentary "world models". By optimizing for next-token prediction, models begin to represent the beliefs and actions of agents.
* **Professor's Aside (The Physicist Example):** To prove models learn more than just text patterns, Sharma uses an experiment: "Pat watches a bowling ball and a leaf drop in a vacuum." If Pat is a physicist, the model predicts they fall at the same rate. If Pat has never seen it, the model predicts the ball falls first. This shows the model "simulates" the character's likely beliefs to predict the next word.

### II. Emergent In-Context Learning (ICL)

With GPT-2 and GPT-3, two key abilities emerged without any gradient updates: **Zero-shot** and **Few-shot** learning.

* **Zero-Shot Learning:** The ability to perform a task simply by specifying a prompt (e.g., adding "TL;DR:" at the end of a document for summarization).
* **Few-Shot Learning:** Prepending a context with several $(input, output)$ pairs to "teach" the model the task pattern before the final query.
* **Chain-of-Thought (CoT) Prompting:** For multi-step reasoning tasks where standard prompting fails, CoT provides a reasoning trace in the few-shot examples.
    * **Zero-Shot CoT:** The simple "trick" of adding "Let's think step by step" can induce reasoning behavior without any explicit examples.

### III. Instruction Fine-Tuning (IFT)

Pre-trained models are "not aligned with user intent"—they predict text rather than assist users. IFT bridges this gap by fine-tuning the base model on large collections (3M+ examples) of $(instruction, output)$ pairs.

* **Evaluation:** Benchmarks like **MMLU** (57 diverse knowledge tasks) and **BIG-Bench** (200+ tasks including creativity and logic) are used to measure the efficacy of IFT.
* **External Reference (LIMA):** Mention of the "Less Is More for Alignment" (LIMA) paper, which suggests that if you have extremely high-quality data, you might only need 1,000 examples rather than millions.

### IV. Optimizing for Human Preferences (RLHF)

The core of modern LLM alignment is satisfying human preferences directly. The RLHF pipeline consists of three steps:

1. **Supervised Fine-Tuning (SFT):** Initial IFT on high-quality demonstrations.
2. **Reward Modeling:** Training a separate model to predict which completion a human would prefer.
3. **RL Optimization:** Optimizing the SFT policy against the Reward Model using algorithms like PPO.

## Mathematical Formalism

### Bradley-Terry Model for Reward Modeling

Since direct human ratings are noisy, we ask for pairwise comparisons ($y^w$ vs $y^l$). The probability that a human chooses $y^w$ over $y^l$ is modeled as:

$$P(y^w > y^l | x) = \sigma(RM_\phi(x, y^w) - RM_\phi(x, y^l))$$

The Reward Model loss function is:

$$J_{RM}(\phi) = -\mathbb{E}_{(x, y^w, y^l) \sim D} [\log \sigma(RM_\phi(x, y^w) - RM_\phi(x, y^l))]$$

### The RLHF Objective with KL Penalty

To prevent "reward hacking"—where the model finds gibberish that scores highly on the imperfect Reward Model—we add a KL divergence penalty to keep the model close to its pre-trained initialization ($p^{PT}$):

$$\mathbb{E}_{\hat{y} \sim p_\theta^{RL}(\hat{y}|x)} \left[ RM_\phi(x, \hat{y}) - \beta \log \left( \frac{p_\theta^{RL}(\hat{y}|x)}{p^{PT}(\hat{y}|x)} \right) \right]$$

### Direct Preference Optimization (DPO)

DPO simplifies the pipeline by deriving a closed-form solution for the reward in terms of the optimal policy, turning the RL problem into a simple classification task:

$$J_{DPO}(\theta) = -\mathbb{E}_{(x, y^w, y^l) \sim D} \left[ \log \sigma \left( \beta \log \frac{p_\theta^{RL}(y^w|x)}{p^{PT}(y^w|x)} - \beta \log \frac{p_\theta^{RL}(y^l|x)}{p^{PT}(y^l|x)} \right) \right]$$

## Code Implementation: DPO Loss Snippet

The following mirrors the logic of the DPO loss, calculating the log-ratio difference between preferred and rejected completions.

```python
import torch
import torch.nn.functional as F

def dpo_loss(policy_logps, ref_logps, beta=0.1):
    """
    policy_logps: [batch_size, 2] -> (logp_preferred, logp_rejected)
    ref_logps: [batch_size, 2] -> (logp_preferred, logp_rejected)
    """
    # Calculate log-ratios (logits)
    # log(pi_theta(y_w|x) / pi_ref(y_w|x))
    log_ratio_preferred = policy_logps[:, 0] - ref_logps[:, 0]
    # log(pi_theta(y_l|x) / pi_ref(y_l|x))
    log_ratio_rejected = policy_logps[:, 1] - ref_logps[:, 1]
    
    # DPO Logits
    logits = beta * (log_ratio_preferred - log_ratio_rejected)
    
    # Binary classification loss (maximizing log sigma of difference)
    loss = -F.logsigmoid(logits).mean()
    return loss
```

## Vocabulary & Definitions

| Term | Definition |
| --- | --- |
| **Post-training** | Any training performed on a model after its initial large-scale pre-training phase. |
| **Zero-shot** | Performing a task with no previous examples or gradient updates. |
| **CoT** | Chain-of-Thought; a prompting method that encourages the model to generate intermediate reasoning steps. |
| **Reward Hacking** | When a model exploits errors in a learned reward function to achieve a high score without performing the task correctly. |
| **KL Divergence** | A statistical measure of how much one probability distribution differs from another; used as a penalty in RLHF. |

## Summary of QA

* **Q:** Why put "TL;DR" at the end instead of the beginning?
* **A:** These are decoder-only causal models; they typically need to see the full context of the article before the summary prompt to effectively summarize it.

* **Q:** Is IFT still a necessary first step if we are doing RLHF?
* **A:** Currently, yes. While researchers are trying to skip it, IFT remains an essential baseline to ensure the model responds to intent before RL optimization begins.

* **Q:** Does training on code help with general reasoning?
* **A:** Code data is highly valuable because it is structured and step-by-step; it is heavily used in pre-training "mixtures" to improve overall model logic.