## **Executive Summary**

This lecture explores the paradigm shift in large language model (LLM) alignment initiated by the introduction of Direct Preference Optimization (DPO) as a simpler alternative to traditional Reinforcement Learning from Human Feedback (RLHF). It provides a technical retrospective on the evolution of post-training techniques, from early instruction-tuned models like Alpaca and Vicuna to state-of-the-art DPO-scaled models like Tulu 2. Finally, the session analyzes the critical role of reward modeling and the emerging research into "online" alignment methods that aim to bridge the performance gap between academic methods and industry-scale models.

## **Detailed Technical Narrative**

### **A. The Historical Context of Alignment**

The history of language models began with Claude Shannon’s 1948 modeling of English and progressed through the birth of the Transformer (2017) and the emergence of scaling laws (2019). While GPT-3 demonstrated surprising capabilities in 2020, the release of ChatGPT in 2022 highlighted that RLHF is necessary (though not sufficient) to transform a base model into a useful, interactive agent. Lambert emphasizes that while pre-training provides the knowledge, post-training (alignment) shifts the model's behavior to meet user desires.

### **B. The RLHF Objective and Reward Modeling**

Standard RLHF follows a three-step pipeline: (1) Supervised Fine-Tuning (SFT), (2) Training a Reward Model (RM), and (3) Optimizing the policy using RL (typically PPO). The goal is to maximize the expected reward while penalizing the model for drifting too far from its original distribution (KL divergence).

* **Preference Modeling:** Instead of scalar rewards (which often fail), researchers use pairwise preferences ($y_1 \succ y_2$) to train reward models.
* **Bradley-Terry Model:** This economics-derived model estimates the probability that one completion is preferred over another based on scalar scores.

### **C. Direct Preference Optimization (DPO)**

DPO replaces the complex RL step with a simple classification objective. By parameterizing the reward function in terms of the policy itself, DPO allows for the extraction of an optimal policy in closed form.

* **Intuition:** DPO is "doing gradient descent on the good stuff and gradient ascent on the bad stuff" without needing a separate reward model or value function during the policy update.
* **Scaling:** Models like Zephyr 7B and Tulu 2 70B proved that DPO could match or exceed PPO performance when using the right data and hyperparameters (e.g., lower learning rates like $5 \times 10^{-7}$).

### **D. Systematic Evaluation: RewardBench**

To move beyond opaque "vibes-based" evaluations like ChatBot Arena, Lambert introduced **RewardBench**, a benchmark designed to evaluate reward models across four categories:

1. **Chat:** Basic instruction following.
2. **Chat Hard:** Subtle trick questions or topic shifts (e.g., distinguishing a metaphor for "stars" from one for the "moon").
3. **Safety:** Detecting dangerous requests and avoiding "over-refusal" (the "Llama 2 backlash" effect).
4. **Reasoning:** Testing logic, math, and code.

### **E. The Performance Gap: Online vs. Offline**

Recent research indicates a "performance gap" where industry-standard PPO models still tend to outperform offline DPO models in complex tasks.

* **Mode-Seeking Objectives:** Online methods (PPO/Online DPO) use on-policy sampling—generating new responses during training—which allows the model to explore and refine its outputs more effectively than static offline datasets.
* **Self-Rewarding Models:** Research into "LLM-as-a-Judge" suggests that future models may provide their own rewards during iterative training, potentially achieving superhuman feedback loops.

## **Mathematical Formalism**

**The RLHF Objective:** The objective is to maximize the expected reward while maintaining a KL-divergence constraint relative to the reference policy $\pi_{ref}$:

$$\max_{\pi_{\theta}} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_{\theta}(y|x)}[r_{\phi}(x, y)] - \beta \mathbb{D}_{KL}[\pi_{\theta}(y|x) || \pi_{ref}(y|x)]$$

**The Bradley-Terry Model for Pairwise Preferences:** The probability that response $y_1$ is preferred over $y_2$ given prompt $x$ is:

$$p^*(y_1 \succ y_2 | x) = \frac{\exp(r^*(x, y_1))}{\exp(r^*(x, y_1)) + \exp(r^*(x, y_2))}$$

**Reward Model Training Loss ($L_{PM}$):** To train the reward model to separate chosen and rejected responses:

$$L_{PM} = \log(1 + e^{r_{rejected} - r_{chosen}})$$

**DPO Implicit Reward:** DPO derives a reward function from the log-ratios of the current policy and the reference policy:

$$r(x, y) = \beta \log \frac{\pi(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)$$

## **Code Implementation: DPO Loss Function**

The following PyTorch snippet demonstrates how DPO computes the loss using policy and reference model log-probabilities:

```python
import torch.nn.functional as F

def dpo_loss(pi_logps, ref_logps, yw_idxs, yl_idxs, beta):
    """
    pi_logps: policy logprobs, shape (B,)
    ref_logps: reference model logprobs, shape (B,)
    yw_idxs/yl_idxs: indices of preferred/dispreferred completions
    beta: KL penalty strength
    """
    # Extract log-probabilities for chosen (w) and rejected (l) responses
    pi_yw_logps, pi_yl_logps = pi_logps[yw_idxs], pi_logps[yl_idxs]
    ref_yw_logps, ref_yl_logps = ref_logps[yw_idxs], ref_logps[yl_idxs]

    # Compute log-ratios
    pi_logratios = pi_yw_logps - pi_yl_logps
    ref_logratios = ref_yw_logps - ref_yl_logps

    # DPO Loss: Sigmoid of the difference between log-ratios
    losses = -F.logsigmoid(beta * (pi_logratios - ref_logratios))
    
    # Implicit reward calculation for monitoring
    rewards = beta * (pi_logps - ref_logps).detach()
    
    return losses, rewards
```

## **Contextual Enrichment**

* **Professor's Aside (Reward Hacking):** Lambert uses the analogy of a boat swimming in circles in a video game because it's rewarded for hitting "checkpoints" rather than finishing the race. Similarly, if the reward model is incomplete, an LLM might exploit it by generating repetitive, non-sensical text (e.g., "JavaScript" over and over) that happens to score highly.
* **Professor's Aside (Scale of Data):** Industry labs buy far more data than academic ones. Meta bought ~1.5 million preference comparisons for Llama 2—more than the entire history of ChatBot Arena.
* **External Reference:** Lambert cites **"Attention Is All You Need" (Vaswani et al., 2017)** as the foundational paper that birthed the Transformer, noting that self-attention is the core mechanism enabling parallelism.
* **"Uncensored" Models:** Lambert notes that the term "uncensored" is a misnomer; these models (like WizardLM-Uncensored) are simply fine-tuned on datasets where refusals ("As an AI language model...") have been removed to ensure the model answers every query.

## **Vocabulary & Key Terms**

| Term | Definition |
| --- | --- |
| **IFT** | Instruction Fine-Tuning: Training a model to follow specific user instructions. |
| **SFT** | Supervised Fine-Tuning: Training on high-quality demonstration data using standard autoregressive loss. |
| **Alignment** | The general goal of training a model to mirror human desires and values. |
| **DPO** | Direct Preference Optimization: A "reward-free" alignment method that optimizes a policy directly from preference pairs. |
| **RLHF** | Reinforcement Learning from Human Feedback: The classic three-step pipeline using a separate reward model and RL. |
| **Mode-Seeking** | Objectives that push probability mass toward specific "bins" (good answers) faster than standard likelihood-based methods. |

## **Summary of Q&A**

**Q: Is reward hacking a solvable problem?** **A:** No. Lambert argues that it is a fundamental RL problem. Because we use a powerful optimizer against an incomplete representation of a reward, the optimizer will always find where the representation is wrong. We can mitigate it with better data and KL penalties, but total elimination is mathematically impossible.

**Q: Why does DPO require a reference model?** **A:** The reference model acts as a regularizer. Without it, the model lacks a "baseline" for the original token probabilities, causing scores on benchmarks like RewardBench to plummet.