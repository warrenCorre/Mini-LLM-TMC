# TMC Mini LLM Code Guide

This project is a small, high-reliability local TMC assistant. It is designed to provide verified answers based only on approved TMC training data.

## ?? The "Adaptive Brain" Architecture (RAG)

The assistant does not rely on raw text generation (which can hallucinate). Instead, it uses a **Retrieval-Augmented Generation (RAG)** approach with a **Semantic Intelligence Layer**.

### How the Brain Works
The model uses `all-MiniLM-L6-v2` (a Sentence Transformer) to convert text into mathematical vectors (embeddings). This allows the agent to understand **meaning** rather than just matching keywords.

#### 1. True Offline Execution
To ensure the model works without an internet connection, the agent bypasses the HuggingFace online check by loading the model directly from the local cache path on the hard drive.

#### 2. The Memory (Knowledge Base)
At startup, the agent reads `data/train.txt`. It embeds **both the Questions and the Answers**. This creates a map of all verified TMC information.

#### 3. The Intelligence Flow
When a user enters a prompt, the brain follows this logic:

- **Step 1: Intent Detection** $\rightarrow$ It checks if the user is asking for the source of a quote (e.g., "Where does this line belong?").
- **Step 2: Semantic Matching** $\rightarrow$ It compares the prompt's vector against all stored Question and Answer vectors.
- **Step 3: Response Routing**:
    - **Quote Identification**: If the user asks "where does this belong" and a match is found in an Answer $\rightarrow$ The agent tells the user which **Topic** it belongs to.
    - **High Confidence Match**: If the prompt matches a verified Question $\rightarrow$ The agent returns the verified **Answer**.
    - **Low Confidence / Scope Check**:
        - If "TMC" is mentioned or a weak match is found, it explains its scope and lists supported topics.
        - Otherwise, it asks the user to stay on topic.

---

## ??? Project Files

| File | Purpose |
| :--- | :--- |
| `agent.py` | **The Primary Interface.** Contains the Semantic Brain, RAG logic, and the chat loop. |
| `train.py` | **The Trainer.** Teaches the `MiniGPT` model to recognize character patterns from `data/train.txt`. |
| `model.py` | **The Architecture.** Defines the Transformer (MiniGPT) neural network. |
| `generate.py` | **The Testing Tool.** Provides a single-prompt interface with the same RAG reliability as the agent. |
| `data/train.txt` | **The Source of Truth.** The only place approved knowledge is stored. |
| `checkpoints/mini_llm.pt` | **The Weights.** The saved state of the trained neural network. |
| `requirements.txt` | **Dependencies.** Includes `torch`, `sentence-transformers`, and `numpy`. |

---

## ?? `data/train.txt` Format
The knowledge base must follow this strict pattern for the brain to work:

```text
Topic: TMC Vision
Question: What is the vision of TMC?
Answer: TMC envisions a model institution...
```

---

## ?? Safe Update Workflow

To add or change TMC knowledge:
1. Edit `data/train.txt` following the `Topic/Question/Answer` format.
2. Run `python train.py` to update the neural network checkpoint.
3. Run `python agent.py` to talk to the updated assistant.

## ?? Reliability Guardrails
To prevent the model from inventing facts (hallucinating), the agent is programmed to:
1. **Prioritize Verified Data**: It will always try to find a match in `train.txt` before doing anything else.
2. **Limit Scope**: If a prompt doesn't relate to the embedded knowledge, it is blocked by the similarity threshold.
3. **Identify Quotes**: By embedding answers, it can verify if a user is quoting the official text and link it back to the correct topic.
