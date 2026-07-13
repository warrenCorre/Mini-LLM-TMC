# TMC Mini LLM Code Guide

This project is a small local TMC assistant. It is intentionally focused on only five topics:

- Vision
- Mission
- Goal
- Philosophy
- Slogan

It has two answer methods:

1. It first looks for a verified answer in its TMC training data.
2. If no verified answer matches, it can use a small character-level Transformer model as a fallback.

The first method is what makes important TMC answers reliable, even when a person uses different wording.

## What happens when the program runs

The whole program follows this flow:

```text
User types a question
        |
        v
agent.py cleans and checks the wording
        |
        +--> Matches Vision, Mission, Goal, Philosophy, or Slogan
        |        |
        |        v
        |    Returns the verified answer from data/train.txt
        |
        +--> Does not match a supported topic
                 |
                 +--> Mentions TMC: explains the five-topic scope
                 |
                 +--> Other prompt: uses the small trained model as a fallback
```

When the project is trained, the flow is different:

```text
data/train.txt
        |
        v
train.py turns every character into a number
        |
        v
model.py learns to predict the next character
        |
        v
checkpoints/mini_llm.pt is saved
        |
        v
agent.py and generate.py can load and use the new checkpoint
```

## Important functions in `agent.py`

| Function or value | What it does in the program |
| --- | --- |
| `device` | Chooses CUDA when an NVIDIA GPU is available; otherwise uses the CPU. |
| `torch.load(...)` | Opens the trained checkpoint so the assistant can use the saved vocabulary, settings, and learned weights. |
| `encode(s)` | Converts each supported character in a prompt into its numeric vocabulary ID. It raises a clear error instead of silently deleting unsupported characters. |
| `decode(tokens)` | Converts generated numeric character IDs back into normal text. |
| `load_knowledge_base()` | Reads every `Question:` and `Answer:` pair in `data/train.txt`. This creates the list of verified TMC answers used by the agent. |
| `KNOWLEDGE_BASE` | Stores the approved question-and-answer pairs after the program starts. |
| `clean_text(text)` | Removes unwanted carriage-return characters and prevents an empty reply. |
| `type_out(text, delay)` | Prints an answer one character at a time to create the typing effect. |
| `save_chat_log(...)` | Writes the current conversation to `chat_log.txt` when the user enters `/save`. |
| `build_model_prompt(prompt)` | Adds `Question:` and `Answer:` labels when a fallback prompt needs the same style as the training data. |
| `curated_answer(prompt)` | The main safety and reliability function. It identifies the user's intended TMC topic and returns the matching verified answer. |
| `generate_response(prompt)` | Calls `curated_answer()` first. Only when no verified answer is available does it ask the neural model to generate text. |

### How `curated_answer()` makes answers smarter

The function does not require users to type the exact official question. It recognizes intent signals and maps them to one of the five trusted answers.

For example:

```text
"What future does TMC aspire to?"
```

contains `future` and `aspire`, so it returns the Vision answer.

```text
"How does TMC prepare learners for work?"
```

contains `prepare`, so it returns the Mission answer.

```text
"What does TMC believe education to be?"
```

contains `believe`, so it returns the Philosophy answer.

The function also catches words such as `objective`, `vocation`, `motto`, `tagline`, `faith in God`, `self-reliant`, and `employable`. This is why the agent handles many twisted questions without needing a large model.

If a prompt mentions TMC but does not concern one of the five approved topics, the function returns a scope message. This protects the assistant from presenting unverified information as fact.

## Project files

| File or folder | Purpose |
| --- | --- |
| `agent.py` | Interactive chat program. Run this to talk to the assistant. |
| `train.py` | Trains a new model from `data/train.txt` and saves the checkpoint. |
| `generate.py` | Generates one response from a single prompt. |
| `model.py` | Defines the Transformer neural-network architecture. |
| `data/train.txt` | The approved TMC knowledge used for training and verified answers. |
| `checkpoints/mini_llm.pt` | The already-trained model file. |
| `requirements.txt` | Python packages required by the project. |
| `README.md` | Short setup and usage notes. |

## `data/train.txt`: the approved knowledge base

`data/train.txt` is the most important content file. It uses a simple pattern:

```text
Topic: TMC Vision
Question: What is the vision of TMC?
Answer: TMC envisions a model institution...
```

Each `Question` and `Answer` pair teaches the model and is also read directly by `agent.py`.

The file includes several ways to ask about the same topic. For example, the vision may be asked as "What is the vision of TMC?" or "What future does TMC hope to achieve?" This helps the project understand reworded questions.

Only place verified, approved TMC information in this file. Do not add unrelated history, programs, or claims unless the project scope is intentionally expanded.

## `agent.py`: the chat assistant

Run this file for an interactive conversation:

```powershell
python agent.py
```

### Loading the trained model

At startup, the program loads `checkpoints/mini_llm.pt`. The checkpoint contains:

- the learned model weights;
- the character vocabulary;
- model settings such as embedding size, number of layers, and context length.

The checkpoint lets the project answer without training every time.

### Loading verified answers

`load_knowledge_base()` reads every `Question:` and `Answer:` pair from `data/train.txt` and stores it in `KNOWLEDGE_BASE`.

This means the assistant can return approved answers exactly instead of guessing.

### Understanding twisted or reworded questions

`curated_answer(prompt)` is the key reliability function.

It converts the user's prompt to lowercase, removes punctuation, and looks for intent signals. Examples:

| Detected wording | Answer topic |
| --- | --- |
| `vision`, `future`, `aspiration`, `model institution` | Vision |
| `mission`, `purpose`, `prepare`, `employable` | Mission |
| `goal`, `objective`, `whole individual`, `vocation` | Goal |
| `philosophy`, `belief`, `faith in God`, `excellence` | Philosophy |
| `slogan`, `motto`, `tagline`, `public educational services` | Slogan |

For example, the question below does not use the word `mission`:

```text
How does TMC prepare learners for work?
```

The word `prepare` tells the assistant to return the verified Mission answer.

If someone asks about TMC but not one of the five supported topics, the assistant explains its scope rather than inventing information.

### Fallback generation

If a prompt does not match the verified knowledge base, `generate_response()` can call the neural model's `generate()` method.

Because this is a very small character-level model, fallback output can be less reliable than verified answers. For official TMC information, add a clear question-and-answer entry to `data/train.txt` so the direct answer path is used.

### Chat commands

Inside the chat program:

| Command | Action |
| --- | --- |
| `/exit` | Closes the assistant. |
| `/clear` | Clears the temporary chat log. |
| `/save` | Saves the chat to `chat_log.txt`. |
| `/fast` | Makes the typing effect faster. |
| `/slow` | Makes the typing effect slower. |
| `/temp 0.8` | Changes the fallback model temperature. |

Temperature affects only generated fallback text. It does not change verified answers.

## `train.py`: training a new checkpoint

Run this only after changing `data/train.txt`:

```powershell
python train.py
```

The training script does the following:

1. Reads all text from `data/train.txt`.
2. Builds a character vocabulary from that text.
3. Splits the text into training and validation data.
4. Creates a `MiniGPT` model from `model.py`.
5. Repeatedly predicts the next character and improves the model using its mistakes.
6. Saves the result to `checkpoints/mini_llm.pt`.

### Important functions in `train.py`

| Function or section | What it does in the program |
| --- | --- |
| Hyperparameters | Sets the training size, speed, context length, and model shape. |
| `encode(s)` | Changes training text into character IDs. |
| `decode(tokens)` | Changes character IDs back to readable text for the training sample shown at the end. |
| `get_batch(split)` | Selects small random pieces of training or validation text. The model sees one piece and tries to predict the next character in it. |
| `estimate_loss(model)` | Measures how many prediction mistakes the model makes on training and validation text. Lower loss generally means the model is learning the text patterns better. |
| `optimizer = torch.optim.AdamW(...)` | Creates the optimizer that adjusts the model's weights after each mistake. |
| Training loop | Repeats: get a batch, make predictions, calculate loss, backpropagate the error, and update the model. |
| Checkpoint dictionary | Packages the model weights, vocabulary, and configuration together so future programs can load the exact same model. |

The validation split is important. It lets the program check whether the model is learning general text patterns from the approved corpus rather than only memorizing the exact samples it was just shown.

### Important CPU settings

The project uses a compact CPU profile when no CUDA GPU is available:

```python
batch_size = 8
block_size = 96
max_iters = 800
n_embd = 64
n_head = 4
n_layer = 2
dropout = 0.0
```

What these mean:

- `batch_size`: how many text examples train at the same time.
- `block_size`: how many characters the model can look at at once.
- `max_iters`: number of training steps.
- `n_embd`: size of the internal character representation.
- `n_head`: number of attention heads per Transformer block.
- `n_layer`: number of Transformer blocks.
- `dropout`: random training noise; it is set to `0.0` because this small, focused corpus benefits from memorization.

The script checks that the training text is long enough before starting. This prevents errors when the corpus is too short for the selected context length.

## `model.py`: the neural network

`model.py` contains the small Transformer model named `MiniGPT`.

### `Head`

A `Head` is one causal self-attention head. It decides which earlier characters are useful when predicting the next character. Its causal mask prevents the model from seeing future characters.

### `MultiHeadAttention`

This combines several attention heads. Multiple heads allow the model to look for different patterns at the same time.

### `FeedForward`

This is a small neural network applied after attention. It helps transform the information learned by attention.

### `Block`

A `Block` combines attention, feed-forward processing, skip connections, and layer normalization. The model uses several blocks in sequence.

### `MiniGPT`

`MiniGPT` adds character embeddings and position embeddings, passes them through the Transformer blocks, then predicts the next character.

Its `generate()` method produces output one character at a time. It also rejects a temperature of zero or less, preventing an invalid division error.

### What happens inside `MiniGPT.forward()`

`forward()` is the model's main calculation function. When it receives character IDs, it:

1. Finds each character's learned embedding, which is its internal numeric representation.
2. Adds a position embedding so the model knows where every character appears in the text.
3. Sends the combined information through the Transformer blocks.
4. Produces a score for every possible next character.
5. Calculates loss when the correct next character is supplied during training.

During normal chat generation, there is no correct next character supplied. The model simply uses its scores to choose the next character, adds it to the prompt, and repeats.

### What happens inside `MiniGPT.generate()`

For each new character:

1. It keeps only the most recent characters that fit within `block_size`.
2. It calls `forward()` to predict possible next characters.
3. It applies `temperature` to control how random the selection is.
4. It samples one character and appends it to the text.

Lower temperature makes output more predictable. Higher temperature makes output more varied but also more likely to be inaccurate. Verified answers from `curated_answer()` do not use temperature.

## `generate.py`: one-time generation

Use this when you want one prompt instead of a chat session:

```powershell
python generate.py
```

It loads the same checkpoint as `agent.py`, asks for a prompt, and prints generated text. It validates unknown characters and trims long prompts to the model context limit so it does not crash.

## Safe update workflow

Use this process whenever you add approved TMC knowledge:

1. Back up `data/train.txt` if needed.
2. Add clear `Topic`, `Question`, and `Answer` entries.
3. Add several truthful reworded questions for the same answer.
4. If a new topic needs special wording support, update `intent_signals` in `agent.py`.
5. Run `python train.py`.
6. Test the exact question, a short question, and a reworded question in `python agent.py`.

Example test set for the Vision:

```text
What is the vision of TMC?
TMC vision
What future does TMC aspire to?
```

## Important limitation

This is not a large general-purpose chatbot. Its strength is giving consistent, approved answers within its five-topic TMC scope. If a question is outside that scope, add verified data only after the information has been approved.
