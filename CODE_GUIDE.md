# TMC Mini LLM Code Guide

`tmc-mini-llm` is a local, focused TMC assistant. Its approved knowledge covers TMC principles, model identity, history, recognition, enrollment, programs, achievement, and access:

- TMC Vision
- TMC Mission
- TMC Goal
- TMC Philosophy
- TMC Slogan
- Model Identity
- Model Creator

It is designed to answer reworded questions and identify which topic an official quoted line belongs to. It does not use the small text-generation model to invent answers in the chat interface.

## How the program works

```text
data/train.txt
     |
     v
agent.py reads every Topic / Question / Answer entry
     |
     v
Local all-MiniLM-L6-v2 model converts questions and answers into embeddings
     |
     v
User enters a question or quoted line
     |
     +--> Semantic match to approved knowledge --> verified answer
     |
     +--> Quote-source request --> topic name, such as "TMC Goal"
     |
     +--> No strong match --> scope reminder
```

An embedding is a list of numbers that represents the meaning of text. This lets the assistant compare similar ideas even when the user does not use the exact official wording.

## Important project files

| File or folder | What it does |
| --- | --- |
| `agent.py` | Main chat program. It loads the local semantic model, searches the approved knowledge, handles quoted lines, and runs the chat loop. |
| `data/train.txt` | Source of truth for the five approved TMC statements, model name, creator, and question examples. |
| `train.py` | Trains the small MiniGPT character model from `data/train.txt` and saves its checkpoint. |
| `model.py` | Defines the MiniGPT Transformer architecture used by training and `generate.py`. |
| `generate.py` | A separate one-prompt character-generation tester. It is not the verified-answer path used by `agent.py`. |
| `checkpoints/mini_llm.pt` | Saved MiniGPT checkpoint created by `train.py`. |
| `requirements.txt` | Required Python packages, including PyTorch and Sentence Transformers. |

## `data/train.txt`: approved TMC knowledge

The assistant reads entries in this format:

```text
Topic: TMC Goal
Question: What is the goal of TMC?
Answer: TMC aims at evolving a whole individual as a child of God...
```

The `Topic` is used when the assistant identifies a quoted line. The `Question` provides ways users may ask about the topic. The `Answer` is the official response returned to the user.

The current corpus repeats the exact approved Vision, Mission, Goal, Philosophy, and Slogan answers under different truthful question phrasings. This improves semantic matching without adding new TMC facts.

## `agent.py`: semantic answer system

### Offline semantic model

`agent.py` uses the local `all-MiniLM-L6-v2` Sentence Transformer. It sets these environment variables:

```python
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
```

The model is loaded from the configured local Hugging Face cache path, not downloaded while the agent runs. If the local model is missing, the agent prints an error and stops rather than silently switching to an online model.

### `load_knowledge_base()`

This function reads `data/train.txt` line by line. For every complete `Topic`, `Question`, and `Answer` entry, it creates a dictionary such as:

```python
{
    "topic": "TMC Goal",
    "question": "What is the goal of TMC?",
    "answer": "TMC aims at evolving a whole individual..."
}
```

The resulting list is stored in `KNOWLEDGE_BASE`.

### Question and answer embeddings

After loading the knowledge base, the program places both every question and every answer into `ALL_TEXT_SAMPLES`. `semantic_model.encode()` creates an embedding for each sample and stores it in `ALL_EMBEDDINGS`.

Embedding both fields matters:

- A normal question can match a stored **question**.
- A quoted official phrase can match a stored **answer**.

`SAMPLE_METADATA` preserves the link between each embedding and its original knowledge-base entry.

### `normalize_for_matching(text)`

This function lowercases text and uses Python's `difflib.get_close_matches()` to correct small spelling mistakes before semantic matching. It compares words only against a bounded `KNOWN_TERMS` set containing approved TMC and model-identity vocabulary.

Examples it can recognize include:

| Typed text | Used for matching |
| --- | --- |
| `vison` | `vision` |
| `mssion` | `mission` |
| `phlsphy` | `philosophy` |
| `indivual` | `individual` |
| `proffesional` | `professional` |

Words shorter than four characters and words that are not close enough to an approved term remain unchanged. This prevents unrelated names from being automatically rewritten. The displayed user message is never changed.

### `best_knowledge_match(text)`

This function converts the incoming text into an embedding, compares it with every stored embedding using cosine similarity, and returns:

- the closest question or answer entry; and
- its confidence score.

Cosine similarity measures how close two pieces of text are in meaning. A higher score indicates a closer semantic match.

### `generate_response(prompt)`

Despite its name, this function does not generate new text. It chooses a verified response using this order:

1. Detect whether the user is asking where a quoted line belongs.
2. If a quote is present, extract the quoted text and match only that text. This prevents words such as “where does this belong?” from weakening the match.
3. Return `That line belongs to the TMC Goal.` (or another topic) when a quote-source match is strong enough.
4. For regular questions with a strong semantic match, return the exact approved answer.
5. For weak or unrelated matches, show a scope reminder listing the supported TMC and model-identity topics.

### Quote identification examples

These can be written in different ways:

```text
where is this line belong? "whole indivual as a child of god"
where is this belong? "member of democratic society"
which section is this? "education is life and growth"
```

The first two identify **TMC Goal**. The third identifies **TMC Philosophy**. The assistant accepts straight quotes (`"`) and curly quotes (`“ ”`).

## Scope protection

The assistant is intentionally limited to approved TMC information plus the two approved model-identity topics. If it cannot find a strong approved match, it does not invent an answer. It responds with either:

- a TMC-specific request to rephrase; or
- a reminder to stay within the approved TMC principles or model-identity scope.

### Institution-identity guard

Before semantic matching, `agent.py` checks for another institution label. It rejects prompts such as `TPC vision`, `ABC mission`, or `Harvard University philosophy` instead of allowing their similarity to TMC wording to produce a false answer. The guard recognizes:

- uppercase or lowercase short labels before a principle word;
- explicit words such as `school`, `college`, or `university` when TMC is not mentioned.

`TMC vision` remains valid and is matched normally.

### Short-input guard

Standalone unknown inputs are rejected before semantic matching. For example, `tpc`, `harvard`, and `mabini` receive a scope reminder instead of being guessed as TMC or model-identity questions. Supported short prompts such as `TMC vision`, `model name`, and `who created` remain eligible for matching.

This is a reliability feature, not a general-chat limitation by accident. The assistant can also answer the two approved identity questions: its model name is `TMCminiGPT`, and its creator is `Warren Corre`.

## `train.py` and `model.py`

### Why train the MiniGPT checkpoint?

`train.py` builds a small character-level Transformer called `MiniGPT` from the contents of `data/train.txt`. It saves the result to `checkpoints/mini_llm.pt`.

Run training after changing approved knowledge:

```powershell
python train.py
```

The semantic system in `agent.py` reads `data/train.txt` directly each time it starts, so its verified-answer knowledge updates immediately after a data change. Training is still needed to keep the separate MiniGPT checkpoint synchronized for `generate.py` and future model work.

### Important training functions

| Function or section | Purpose |
| --- | --- |
| `encode()` | Changes each character in the training text into a numeric ID. |
| `get_batch()` | Selects random text slices for a training step. |
| `estimate_loss()` | Measures prediction loss on training and validation text. |
| Training loop | Predicts next characters, calculates error, and updates model weights. |
| Checkpoint save | Stores weights, vocabulary, and model configuration in `checkpoints/mini_llm.pt`. |

### `model.py`

`model.py` defines the MiniGPT architecture. It includes causal self-attention, multi-head attention, feed-forward layers, normalization, and a `generate()` method. The causal mask stops the model from seeing future characters while it is predicting the next character.

## Chat commands

| Command | Action |
| --- | --- |
| `/exit` | Closes the chat assistant. |
| `/clear` | Clears temporary chat history. |
| `/save` | Saves the conversation to `chat_log.txt`. |
| `/fast` | Speeds up the typing effect. |
| `/slow` | Slows down the typing effect. |

## Safe update workflow

1. Confirm the new information is official and approved.
2. Add or revise `Topic`, `Question`, and `Answer` entries in `data/train.txt`.
3. Keep answers factual; do not add unverified claims.
4. Add truthful alternative question phrasings when needed.
5. Run `python train.py` to refresh the checkpoint.
6. Restart `python agent.py` so it rebuilds its local semantic embeddings.
7. Test an official question, a reworded question, a typo, and a quoted-line question.

Example test set:

```text
What is the vision of TMC?
What future does TMC aspire to?
where is this belong? "member of democratic society"
What is 2 + 2?
tpc
harvard
mabini
model name
who made you?
```

Expected behavior:

- The first two return Vision.
- The third returns `TMC Goal`.
- `What is 2 + 2?`, `tpc`, `harvard`, and `mabini` receive scope reminders.
- `model name` returns `TMCminiGPT`.
- `who made you?` returns `Warren Corre`.

These tests cover normal semantic matching, quoted-line matching, unrelated questions, unknown short inputs, and model-identity questions.
