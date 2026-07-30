# Mnemosyne — Continual Learning & Parameter-Efficient Fine-Tuning Labs

A set of hands-on labs exploring **catastrophic forgetting** in neural networks and the
techniques used to prevent it — from classic sequential-task training, through
knowledge distillation, to modern parameter-efficient fine-tuning (LoRA).

Named after Mnemosyne, the Greek goddess of memory — fitting, since the whole
series is about stopping models from forgetting what they've already learned.

---

## Contents

### `day1-6_adaptive_ai_imdb_forgetting.ipynb`
**Theme: causing forgetting, then fixing it with distillation.**

- **Day 1 — Text Representation & Token Embeddings:** Builds the base sentiment
  classifier on the **IMDB movie reviews dataset** (12,000 train / 3,000 val / 5,000 test).
  Establishes a reusable backbone: `TextVectorization (20k vocab) → Embedding → GlobalAveragePooling → Dense`.
- **Day 2 — The Language Amnesia Disaster:** Takes the Day 1 model and retrains it
  sequentially on an **SMS spam dataset**. Demonstrates catastrophic forgetting —
  sentiment accuracy collapses after the model learns spam detection.
- **Day 3 — Measuring Memory & Baseline Metrics:** Quantifies the forgetting using
  a continual-learning accuracy matrix: **Average Task Accuracy (ATA)**,
  **Backward Transfer (BWT)**, and a joint-training upper-bound baseline.
- **Day 4 — Knowledge Distillation Paradigm:** Introduces soft labels, temperature
  scaling, and distillation loss based on Hinton et al.'s distillation paper and
  Li & Hoiem's *Learning without Forgetting* (LwF).
- **Day 5 — Structuring Teacher-Student Clones:** Builds frozen teacher / trainable
  student model pairs for distillation.
- **Day 6 — Engineering the Custom Distillation Loop:** Implements a full LwF training
  loop — the student learns the new task (spam) while being regularized to match the
  frozen teacher's outputs on the old task (sentiment), preserving prior knowledge
  without needing the original training data.

### `day7_enterprise_scaling_peft.ipynb`
**Theme: comparing how much of a model you actually need to retrain.**

Compares three adaptation strategies on **DistilBERT** fine-tuned for the
**BANKING77** intent-classification dataset (77 banking-related intents):
- **Full fine-tuning** — every parameter updated
- **Head-only training** — backbone frozen, only the classifier head trained
- **LoRA (via the `peft` library)** — small trainable adapter matrices injected
  into the frozen backbone

Evaluates trade-offs across accuracy, training time, and checkpoint/storage size.

### `day8_lora_from_scratch.ipynb`
**Theme: understanding LoRA by building it manually, without a library.**

Implements a custom `LoRALinear` layer from first principles (no `peft` dependency):
- Freezes the original `nn.Linear` layer
- Adds trainable low-rank matrices `A` and `B`
- Verifies zero-output initialization (so the adapter starts as a no-op)
- Trains only `A` and `B`, verifying the base weights remain bitwise unchanged
  after training
- Sweeps across LoRA ranks **r = 2, 4, 8** to compare capacity vs. efficiency

---

## Core concepts covered across the series

| Concept | Where |
|---|---|
| Catastrophic forgetting | Day 2 |
| Stability–plasticity dilemma | Day 2–3 |
| ATA / BWT continual-learning metrics | Day 3 |
| Knowledge distillation (soft labels, temperature) | Day 4 |
| Learning without Forgetting (LwF) | Day 4–6 |
| Full fine-tuning vs. head-only vs. LoRA | Day 7 |
| Manual LoRA implementation & rank sweep | Day 8 |

## How these notebooks were run

Built and run in **Google Colab**. Each notebook installs its own dependencies
in the first code cell (TensorFlow/Keras for Days 1–6, PyTorch + Hugging Face
`transformers`/`datasets`/`peft` for Day 7, and plain PyTorch for Day 8).
