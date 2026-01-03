## Executive Summary

This lecture explores the hardware-level systems and algorithmic strategies necessary to train and fine-tune large-scale neural networks on modern GPU architectures. It covers mixed-precision training (FP16/Bfloat16) to optimize memory and throughput, distributed training strategies (DDP and ZeRO/FSDP) to scale across multiple GPUs, and Parameter-Efficient Fine-tuning (PEFT), specifically LoRA, to adapt massive models with minimal compute overhead. The core objective is to move beyond natural language theory into the practical engineering of training models that exceed the memory capacity of single hardware units.

## Mixed Precision Training

Standard deep learning utilizes 32-bit floating-point (FP32) representations, which require **4 bytes** of memory per parameter. Mixed precision aims to reduce this footprint to **2 bytes** (FP16 or Bfloat16) to prevent CUDA Out-of-Memory (OOM) errors and accelerate matrix multiplications.

### Floating Point Representations

A floating-point number is represented by a sign bit ($S$), an exponent ($E$), and a mantissa/digits ($F$). The formal value is:

$$(-1)^{B} \times 2^{E-127} \times (1 + \sum_{i=1}^{23}b_{23-i}2^{-i})$$

* **FP32:** 8 bits for exponent (range), 23 bits for mantissa (precision).
* **FP16:** 5 bits for exponent, 10 bits for mantissa. This leads to **underflow** where small gradients become zero, and **rounding errors** (e.g., $1.0001$ becomes $1$ in half-precision).
* **Bfloat16:** 8 bits for exponent, 7 bits for mantissa. It maintains the same **dynamic range** as FP32, which allows it to represent the same scale of small/large numbers without the gradient underflow issues typical of FP16.

### Solutions for FP16 Training

Because FP16 has limited precision and range, two techniques are required:

* **Master Weights:** Maintain a copy of model parameters in FP32. Perform the forward and backward passes in FP16, but update the FP32 master weights to ensure precision in small updates.
* **Loss Scaling:** To prevent small gradients from rounding to zero (underflow), the loss is scaled by a large value (e.g., $1000$) before the backward pass. The gradients are then unscaled before the optimizer update.

> **Professor's Aside:** The professor notes that Bfloat16 is the "modern" solution because it sacrifices precision for range, which neural networks are generally robust to. However, it requires newer hardware like A100/H100 GPUs.

### PyTorch Implementation

```python
# Mixed Precision with GradScaler (FP16)
scaler = torch.cuda.amp.GradScaler()

for input, target in data:
    optimizer.zero_grad()
    with torch.autocast(device_type='cuda', dtype=torch.float16): 
        output = model(input)
        loss = loss_fn(output, target)
    
    scaler.scale(loss).backward() 
    scaler.step(optimizer) 
    scaler.update() 
```

## Multi-GPU Training

When a model or batch is too large for one GPU, distributed training becomes necessary.

### 1. Distributed Data Parallel (DDP)

DDP maintains a full copy of the model on every GPU.

* **Process:** Each GPU processes a different data slice, computes local gradients, and synchronizes them via an **All-Reduce** operation.
* **Memory Bottleneck:** DDP stores parameters, gradients, and optimizer states (Adam momentum/variance) on every unit. For a 7.5B parameter model, Adam requires roughly **120GB** per GPU, which is unsustainable.

### 2. ZeRO (Zero Redundancy Optimizer)

ZeRO shards the model state across GPUs to reduce per-unit memory consumption.

| Stage | Name | Sharded Components | Memory Savings |
| --- | --- | --- | --- |
| **Stage 1** | $P_{os}$ | Optimizer States | Shards the 12 bytes of Adam states. |
| **Stage 2** | $P_{os+g}$ | States + Gradients | Deallocates gradient memory immediately after sending to the shard owner. |
| **Stage 3** | $P_{os+g+p}$ | States + Gradients + Params | Full Sharding (FSDP). Model parameters are only gathered when needed for computation. |

### 3. MPI Primitives

* **All-Reduce:** Sums data from all GPUs and distributes the result to all.
* **Reduce-Scatter:** Sums data from all GPUs but each GPU only receives a specific shard of the result.
* **All-Gather:** Gathers shards from all GPUs so every unit has the full vector.

## Parameter-Efficient Fine-tuning (LoRA)

Fine-tuning 175B+ parameter models is computationally impractical. LoRA (Low-Rank Adaptation) addresses this by only updating a small subset of parameters.

### 1. Mathematical Formalism

LoRA assumes weight updates have a low **intrinsic rank**. Instead of updating the original weight matrix $W_0 \in \mathbb{R}^{d \times k}$, we add a low-rank decomposition:

$$W = W_0 + \Delta W = W_0 + \alpha BA$$

Where:

* $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ are trainable matrices.
* $r$ is the rank ($r \ll \min(d, k)$).
* $\alpha$ is a scaling factor for the task-specific update.

### 2. Advantages

* **No Inference Latency:** $BA$ can be merged back into $W_0$ for deployment.
* **Efficiency:** LoRA matches full fine-tuning performance while updating $<1\%$ of parameters.
* **Practice:** Most effective when applied to Query ($W_q$) and Value ($W_v$) matrices in self-attention.

## Contextual Enrichment & Sidebar

### The Professor's Aside: Environmental Impact

The professor highlights the "Green AI" movement, noting that training GPT-3 was estimated to emit as much carbon as running a coal power plant for **10 hours** straight. This serves as a moral and practical incentive for efficient training.

### External Reference: ZeRO Paper

The ZeRO techniques mentioned were developed by Microsoft as part of the **DeepSpeed** project to enable training of trillion-parameter models.

| **Key Terms Sidebar** |  |
| --- | --- |
| **CUDA OOM** | Out-of-Memory error on NVIDIA hardware. |
| **Epsilon  ($\epsilon$)** | Smallest value added to 1 that maintains precision. |
| **All-Reduce** | MPI operation combining data across all parallel nodes. |
| **Intrinsic Rank** | The minimum number of dimensions needed to represent the variation in a dataset or parameter update. |

## Summary of QA

**Q: How does FSDP manage the communication overhead?**
**A:** FSDP (ZeRO Stage 3) overlays communication with computation. While the GPU is performing the forward pass on layer $n$, it is pre-fetching (All-Gathering) the parameters for layer $n+1$ in the background. This "hides" the latency of moving parameters across the network.

**Q: Does ZeRO work on a single GPU?**
**A:** No. ZeRO's primary mechanism is "sharding," which requires multiple GPUs to distribute the memory load. For single GPUs, one must rely on mixed precision and quantization instead.
