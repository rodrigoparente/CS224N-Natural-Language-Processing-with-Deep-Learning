## Executive Summary

This lecture explores the evolving capabilities of Large Language Models (LLMs) to move beyond simple text continuation toward multi-step reasoning and grounded decision-making in digital environments. Murty examines various prompting and distillation techniques—such as Chain-of-Thought and ReSTEM—designed to elicit logical structures, while simultaneously presenting rigorous counterfactual evaluations that question whether these models truly reason or merely memorize complex patterns. The session concludes by recasting decision-making as a generative trajectory modeling problem, introducing "agents" that interact with software environments through causal transformers and iterative relabeling.

## The Taxonomy of Reasoning

Reasoning is defined as the process of using facts and logic to arrive at an answer. In the context of NLP, the lecture distinguishes between three primary logical categories:

* **Deductive Reasoning**: Moving from rules and a premise to a firm conclusion (e.g., "All whales are mammals; all mammals have kidneys; therefore, whales have kidneys").
* **Inductive Reasoning**: Deriving likely conclusions from observations and experiences (e.g., "Creatures with wings are usually birds").
* **Abductive Reasoning**: Drawing the most plausible explanation for a given observation (e.g., a puddle under a car indicating a radiator leak).

Murty notes that LLM research focuses primarily on **informal deductive reasoning**, involving multiple steps of logic applied to everyday or symbolic situations.

## Prompting Strategies for Reasoning

To elicit reasoning behavior from models already optimized for human preference, several prompting paradigms are utilized.

### Chain-of-Thought (CoT) and Self-Consistency

Standard CoT prompting requires the model to produce a rationale before the final answer, often through few-shot in-context examples.

* **Zero-Shot CoT**: A surprising property where simply appending the phrase "Let's think step by step" triggers the generation of reasoning steps.
* **Self-Consistency**: Instead of greedy decoding, the model samples multiple diverse reasoning paths. The final answer is chosen via **majority voting**. This approach consistently outperforms standard CoT and simple ensembling, suggesting that correct reasoning processes tend to reach consensus more often than incorrect ones.

### Least-to-Most Prompting

This decomposition strategy involves two stages:

1. **Stage 1**: Decompose the main question into simpler sub-questions.
2. **Stage 2**: Sequentially solve sub-questions, appending the answer of the previous step to the prompt for the next.

This method shows better generalization to problems requiring more reasoning steps than those provided in the in-context examples.

## 3. Training and Distillation

Scaling reasoning to smaller models (e.g., Llama-13B) is achieved through distillation and iterative self-training.

### Orca: Distilling Explanations

The **Orca** model is fine-tuned on a collection of 5 million samples from FLAN-v2, where GPT-4 or ChatGPT is prompted to provide "informative explanations" along with answers.

* **System Instruction**: "While performing the task think step-by-step and justify your steps".
* **Result**: Orca-13B significantly outperforms other instruction-tuned models like Vicuna and occasionally exceeds ChatGPT on benchmarks like **BigBench-Hard**.

### Reinforced Self-Training (ReSTEM)

This paradigm allows a large model to improve using its own generated rationals.

* **E-Step (Generate)**: Sample multiple rationals and filter them based on answer correctness.
* **M-Step (Improve)**: Update the model via supervised fine-tuning (SFT) on these filtered, correct rationals.
Successive iterations can lead to models that outperform human-provided rationals, as the model learns to favor reasoning paths it can consistently replicate.

## Evaluation and the "Faithfulness" Problem

Murty presents a critical view of whether models are actually reasoning.

* **Faithfulness**: Rationals are often **post-hoc** explanations. Experiments show that if you "early exit" from a rationale or corrupt intermediate steps, the model often still produces the correct final answer, suggesting the answer does not strictly depend on the logic provided.
* **Counterfactual Evaluation**: To test for memorization, researchers use "out-of-distribution" tasks.
    * **Base-9 Arithmetic**: Models perform well in base-10 addition (common in training) but accuracy drops significantly in base-9, where training data is sparse.
    * **Synthetic Alphabets**: Performance on analogical reasoning tasks (e.g., extending sequences) collapses when the standard alphabet is replaced with a scrambled synthetic one, even though humans handle the shift easily.

## Language Model Agents

An agent is an instruction-following policy  that interacts with an environment.

### Mathematical Formalism

The decision-making process is factorized into a trajectory $\tau$ of states $s$ and actions $a$, conditioned on a goal $g$:

$$p(\tau | g) = p(s_1, a_1, s_2, a_2, \dots | g) = \prod_{t} p(s_t | s_{t-1}, a_t) \times \pi(a_t | \tau_{\le t}, g)$$

Where:

* $p(s_t | s_{t-1}, a_t)$ represents the **Transition Dynamics** of the environment.
* $\pi(a_t | \tau_{\le t}, g)$ is the **Agent Policy**, typically modeled by a Causal Transformer.

### Modern Implementation: The ReACT Loop

Agents are often implemented by prompting an LLM in a loop:

```python
# Conceptual ReACT agent loop
def run_agent(goal, environment):
    history = []
    while not task_complete:
        observation = environment.get_state() # Often HTML DOM or pixels
        prompt = f"Action space: {actions}\nGoal: {goal}\nHistory: {history}\nObs: {observation}\nNext Thought and Action:"
        
        # Model generates 'Thought' then 'Action'
        prediction = llm.generate(prompt) 
        thought, action = parse(prediction)
        
        # Execute action in the environment
        result = environment.execute(action)
        history.append((thought, action, result))
```

Note: This effectively treats decision-making as auto-regressive trajectory modeling.

## Agent Benchmarks and Exploration

Murty highlights a significant "prompting gap": without bespoke, few-shot examples, even GPT-4 performs poorly on simple tasks.

| Benchmark | Characteristics |
| --- | --- |
| **MiniWoB++** | Sandboxed browser interactions; short horizon (1-3 actions). |
| **WebArena** | Sandboxed replicas of Amazon, Twitter, Maps; requires multi-tab browsing. |
| **WebLINX** | Real-world website interactions with human-in-the-loop "say" actions. |

### BAGEL and Iterative Relabeling

To scale training data without human supervision, Murty introduces **BAGEL (Bootstrapping Agents by Guiding Exploration with Language)**.

1. **Exploration**: An unconditioned model explores an environment randomly.
2. **Relabeling**: If an agent fails a goal (e.g., "Book a flight") but achieves something else (e.g., "Set origin to SFO"), a second model relabels the trajectory with the achieved task. This creates high-quality synthetic demonstrations from "failed" attempts.

## Vocabulary Sidebar

* **Axiomatic Knowledge**: Self-evident truths used as a starting point for formal reasoning.
* **Faithfulness**: The degree to which a model's generated rationale actually reflects its internal decision process.
* **Grounded Environment**: A setting (like a web browser) where actions have measurable consequences on state.
* **SVG Path**: Scalable Vector Graphics data used in the lecture to show that models can "reason" about shapes from raw code.
* **DOM (Document Object Model)**: The tree-like structure of a webpage, often used as the text-based "observation" for agents.

## Summary of QA

* **On Counterfactuals**: A student asked why base-9 is considered counterfactual. Murty explained that while base-10 addition is ubiquitous in training data, base-9 is rare, making it a perfect "out-of-distribution" test for systematic arithmetic vs. memorization.
* **On Transformer Inputs**: A student questioned the resolution of transformer inputs. Murty clarified that the model resolves three input tokens (previous state, action, and reward/goal) into one output token (next action) in a continuous cycle.