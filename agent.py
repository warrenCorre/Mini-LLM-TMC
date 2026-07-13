import os
import sys
import time
import re
import torch
from pathlib import Path
from model import MiniGPT

# =========================
# Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================
# Load checkpoint
# =========================
checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
vocab_size = checkpoint["vocab_size"]
config = checkpoint["config"]

# =========================
# Encode / Decode
# =========================
def encode(s: str):
    """Encode a prompt without silently changing its wording."""
    unknown = sorted(set(s) - set(stoi))
    if unknown:
        raise ValueError(f"Unsupported characters: {''.join(unknown)!r}")
    return [stoi[c] for c in s]

def decode(tokens):
    return "".join([itos[i] for i in tokens])

# =========================
# Load model
# =========================
model = MiniGPT(
    vocab_size=vocab_size,
    n_embd=config["n_embd"],
    block_size=config["block_size"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"],
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Settings
# =========================
MAX_NEW_TOKENS = 700  # Allow longer multi-line/code responses
TEMPERATURE = 0.4  # Lower temperature gives more stable CPU-trained output
MAX_HISTORY_CHARS = 1000
TYPE_DELAY = 0.015  # mas mababa = mas mabilis mag-type


def load_knowledge_base():
    """Read the clean Question/Answer entries used to train the model."""
    entries = []
    current_question = None
    for line in Path("data/train.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("Question: "):
            current_question = line.removeprefix("Question: ").strip()
        elif line.startswith("Answer: ") and current_question:
            entries.append((current_question, line.removeprefix("Answer: ").strip()))
            current_question = None
    return entries


KNOWLEDGE_BASE = load_knowledge_base()

# =========================
# Helpers
# =========================
def clean_text(text: str) -> str:
    text = text.replace("\r", "").strip()
    return text if text else "..."

def type_out(text: str, delay: float = TYPE_DELAY):
    """
    Simulated streaming / typing effect.
    """
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()

def save_chat_log(chat_history: str, filename: str = "chat_log.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(chat_history)

def build_model_prompt(prompt: str) -> str:
    """
    Match the training-data style so the model gets a familiar prefix.
    """
    lowered = prompt.lower()
    known_prefixes = (
        "topic:",
        "question:",
        "answer:",
        "problem:",
        "explanation:",
        "solution:",
        "analysis:",
        "concept:",
    )
    question_starters = ("what ", "why ", "how ", "when ", "where ", "who ", "which ")

    if lowered.startswith(known_prefixes):
        return prompt

    if prompt.endswith("?") or lowered.startswith(question_starters):
        return f"Question: {prompt}\nAnswer:"

    return f"Topic: {prompt}\n"


def curated_answer(prompt: str):
    """Answer all supported TMC identity questions from verified corpus entries."""
    normalized = re.sub(r"[^a-z0-9 ]+", " ", prompt.lower())
    prompt_words = set(normalized.split())
    if not prompt_words:
        return None

    # Intent words and phrases make the small assistant reliable even when users
    # rephrase the five approved topics instead of using their formal labels.
    intent_questions = {
        "vision": "what is the vision of tmc?",
        "mission": "what is the mission of tmc?",
        "goal": "what is the goal of tmc?",
        "philosophy": "what is the philosophy of tmc?",
        "slogan": "what is the slogan of tmc?",
    }
    intent_signals = {
        "vision": ("vision", "future", "aspiration", "aspirations", "aim to be", "model institution", "self reliant", "skilled manpower", "positive work attitudes"),
        "mission": ("mission", "purpose", "seek to", "seeks to", "prepare", "workplace", "workplaces", "employable", "well trained", "competent professionals"),
        "goal": ("goal", "goals", "objective", "objectives", "whole individual", "vocation", "democratic society", "responsible", "obedient"),
        "philosophy": ("philosophy", "believe", "belief", "education is life", "values guide education", "faith in god", "love of fellowmen", "excellence"),
        "slogan": ("slogan", "motto", "tagline", "catchphrase", "public educational services"),
    }
    for intent, signals in intent_signals.items():
        if any(signal in normalized for signal in signals):
            question = intent_questions[intent]
            for known_question, answer in KNOWLEDGE_BASE:
                if known_question.lower() == question:
                    return answer

    if prompt_words == {"tmc"}:
        for known_question, answer in KNOWLEDGE_BASE:
            if known_question.lower() == "what is tmc?":
                return answer

    if "tmc" in prompt_words or "trinidad municipal college" in normalized:
        return "I can answer questions about TMC's Vision, Mission, Goal, Philosophy, and Slogan. Please ask about one of these topics."

    best_score = 0.0
    best_answer = None
    for question, answer in KNOWLEDGE_BASE:
        question_words = set(question.lower().replace("?", "").split())
        score = len(prompt_words & question_words) / len(prompt_words | question_words)
        if score > best_score:
            best_score = score
            best_answer = answer

    return best_answer if best_score >= 0.5 else None

def generate_response(prompt: str) -> str:
    """
    Generate text based on the prompt using a format similar to data/train.txt.
    """
    exact_answer = curated_answer(prompt)
    if exact_answer:
        return exact_answer

    full_prompt = build_model_prompt(prompt)

    try:
        encoded = encode(full_prompt)
    except ValueError as error:
        return f"I cannot process this prompt. {error}"

    # A Transformer cannot accept more tokens than its learned position table.
    encoded = encoded[-config["block_size"]:]

    context = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE
        )[0].tolist()

    full_output = decode(generated)
    
    # Remove the formatted model prompt from the output
    # The retained context may be shorter than the original prompt.
    prompt_tail = decode(encoded)
    reply = full_output[len(prompt_tail):].strip() if full_output.startswith(prompt_tail) else full_output.strip()
    
    # Keep blank lines and code blocks, but stop if generation drifts into
    # another training entry.
    next_topic_pos = reply.find("\nTopic:")
    if next_topic_pos != -1:
        reply = reply[:next_topic_pos].strip()

    # Limit very long output without destroying normal code formatting.
    if len(reply) > 1200:
        reply = reply[:1200].rstrip() + "..."

    return clean_text(reply)

# =========================
# Intro
# =========================
print("\nMini LLM Agent")
print("Commands:")
print("  /exit   - quit")
print("  /clear  - clear memory")
print("  /save   - save chat")
print("  /fast   - faster typing")
print("  /slow   - slower typing")
print("  /temp X - set temperature, example: /temp 0.8\n")

chat_history = ""

# =========================
# Chat loop
# =========================
while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue

    if user_input.lower() == "/exit":
        print("Agent: Goodbye.")
        break

    if user_input.lower() == "/clear":
        chat_history = ""
        print("Agent: Memory cleared.")
        continue

    if user_input.lower() == "/save":
        save_chat_log(chat_history)
        print("Agent: Chat saved to chat_log.txt")
        continue

    if user_input.lower() == "/fast":
        TYPE_DELAY = 0.005
        print("Agent: Typing speed set to fast.")
        continue

    if user_input.lower() == "/slow":
        TYPE_DELAY = 0.03
        print("Agent: Typing speed set to slow.")
        continue

    if user_input.lower().startswith("/temp "):
        try:
            value = float(user_input.split(" ", 1)[1])
            if value <= 0:
                print("Agent: Temperature must be greater than 0.")
                continue
            TEMPERATURE = value
            print(f"Agent: Temperature set to {TEMPERATURE}")
        except ValueError:
            print("Agent: Invalid temperature value.")
        continue

    response = generate_response(user_input)

    print("Agent: ", end="", flush=True)
    type_out(response, TYPE_DELAY)
    print()

    # Store simpler history - just for logging, not used in generation
    chat_history += f"User: {user_input}\nAgent: {response}\n"

    if len(chat_history) > MAX_HISTORY_CHARS:
        chat_history = chat_history[-MAX_HISTORY_CHARS:]
