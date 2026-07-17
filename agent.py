import os
import sys
import time
import re
import torch
from pathlib import Path
from model import MiniGPT
import numpy as np
from sentence_transformers import SentenceTransformer, util

# =========================
# Semantic Intelligence Layer (RAG) - TRUE OFFLINE
# =========================

# FORCE OFFLINE MODE: This stops the library from even attempting a network connection
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# The EXACT local path where your model is stored on your hard drive
MODEL_PATH = r"C:\Users\Warren Corre\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

try:
    # Load directly from the folder path. 
    # When a path is used instead of a name, the library skips the internet check entirely.
    semantic_model = SentenceTransformer(MODEL_PATH, device="cpu")
except Exception as e:
    print(f"Error loading semantic brain from local path: {e}")
    sys.exit(1)

def load_knowledge_base():
    entries = []
    current_topic = None
    current_question = None
    for line in Path("data/train.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith("Topic: "):
            current_topic = line.removeprefix("Topic: ").strip()
        elif line.startswith("Question: "):
            current_question = line.removeprefix("Question: ").strip()
        elif line.startswith("Answer: ") and current_question:
            entries.append({
                "topic": current_topic,
                "question": current_question,
                "answer": line.removeprefix("Answer: ").strip()
            })
            current_question = None
            current_topic = None
    return entries

KNOWLEDGE_BASE = load_knowledge_base()

ALL_TEXT_SAMPLES = []
SAMPLE_METADATA = [] 

for i, entry in enumerate(KNOWLEDGE_BASE):
    ALL_TEXT_SAMPLES.append(entry["question"])
    SAMPLE_METADATA.append({"type": "q", "index": i})
    ALL_TEXT_SAMPLES.append(entry["answer"])
    SAMPLE_METADATA.append({"type": "a", "index": i})

ALL_EMBEDDINGS = semantic_model.encode(ALL_TEXT_SAMPLES, convert_to_tensor=True)
SUPPORTED_TOPICS = sorted(list(set([entry["topic"] for entry in KNOWLEDGE_BASE])))
TOPICS_STRING = ", ".join(SUPPORTED_TOPICS)

def normalize_for_matching(text: str) -> str:
    """Normalize common spelling slips without changing the user's displayed text."""
    corrections = {
        "indivual": "individual",
        "chld": "child",
        "philosphy": "philosophy",
        "proffesional": "professional",
    }
    normalized = text.lower()
    for incorrect, correct in corrections.items():
        normalized = re.sub(rf"\b{incorrect}\b", correct, normalized)
    return normalized


def best_knowledge_match(text: str):
    """Find the closest approved question or answer for the supplied text."""
    embedding = semantic_model.encode(normalize_for_matching(text), convert_to_tensor=True)
    scores = util.cos_sim(embedding, ALL_EMBEDDINGS)[0]
    index = torch.argmax(scores).item()
    return SAMPLE_METADATA[index], scores[index].item()


def generate_response(prompt: str) -> str:
    normalized = normalize_for_matching(prompt)

    uppercase_acronyms = {
        acronym.lower()
        for acronym in re.findall(r"\b[A-Z]{2,6}\b", prompt)
        if acronym.lower() != "tmc"
    }
    label_match = re.search(
        r"\b([a-z]{2,12})(?:'s)?\s+(vision|mission|goal|philosophy|slogan)\b",
        normalized,
    )
    neutral_labels = {"what", "the", "our", "its", "your", "this", "their"}
    other_labeled_institution = bool(
        label_match
        and label_match.group(1) not in neutral_labels
        and label_match.group(1) not in {"tmc", "trinidad"}
    )
    mentions_other_school = any(
        word in normalized.split()
        for word in ("school", "college", "university")
    ) and "tmc" not in normalized
    if uppercase_acronyms or other_labeled_institution or mentions_other_school:
        return f"I am a specialized TMC assistant. I can only answer questions regarding Trinidad Municipal College, TMC Goal, TMC Mission, TMC Philosophy, TMC Slogan, TMC Vision. Please stay on topic."

    short_prompt_terms = set(normalized.split())
    supported_short_terms = {
        "tmc", "vision", "mission", "goal", "philosophy", "slogan",
        "model", "name", "called", "creator", "created", "made",
    }
    if len(short_prompt_terms) <= 2 and not short_prompt_terms.intersection(supported_short_terms):
        return f"I am a specialized TMC assistant. I can only answer questions regarding Trinidad Municipal College, TMC Goal, TMC Mission, TMC Philosophy, TMC Slogan, TMC Vision. Please stay on topic."

    is_asking_about_source = any(phrase in normalized for phrase in [
        "where is this line belong",
        "where does this line belong",
        "where is this belong",
        "where does this belong",
        "which part is this",
        "which section is this",
        "what topic is this",
        "where is this from",
    ])

    # For source questions, match the quoted line itself—not the surrounding
    # question—so wording such as "where does this belong?" cannot dilute it.
    quoted_parts = re.findall(r'["“](.*?)["”]', prompt)
    is_asking_about_source = is_asking_about_source or (
        bool(quoted_parts) and "where" in normalized and "belong" in normalized
    )
    lookup_text = quoted_parts[-1] if is_asking_about_source and quoted_parts else prompt
    meta, best_score = best_knowledge_match(lookup_text)

    kb_idx = meta["index"]
    match_type = meta["type"]

    if is_asking_about_source and best_score > 0.30:
        return f"That line belongs to the {KNOWLEDGE_BASE[kb_idx]['topic']}."

    if best_score > 0.60:
        return KNOWLEDGE_BASE[kb_idx]["answer"]
            
    if best_score > 0.40:
        return KNOWLEDGE_BASE[kb_idx]["answer"]

    if "tmc" in normalized or "trinidad municipal college" in normalized or best_score > 0.30:
        return f"I see you are asking about TMC. I can specifically provide verified information regarding: Trinidad Municipal College, TMC Goal, TMC Mission, TMC Philosophy, TMC Slogan, TMC Vision. Could you please rephrase your question?"

    return f"I am a specialized TMC assistant. I can only answer questions regarding Trinidad Municipal College, TMC Goal, TMC Mission, TMC Philosophy, TMC Slogan, TMC Vision. Please stay on topic."

# =========================
# Device & Model Loading
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = "checkpoints/mini_llm.pt"

if not Path(checkpoint_path).exists():
    print(f"Error: Checkpoint not found at {checkpoint_path}. Please run train.py first.")
    sys.exit(1)

checkpoint = torch.load(checkpoint_path, map_location=device)
stoi, itos, vocab_size, config = checkpoint["stoi"], checkpoint["itos"], checkpoint["vocab_size"], checkpoint["config"]

model = MiniGPT(
    vocab_size=vocab_size, n_embd=config["n_embd"], block_size=config["block_size"],
    n_head=config["n_head"], n_layer=config["n_layer"], dropout=config["dropout"]
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Interface
# =========================
print("\nTMCminiGPT")
print("Commands: /exit, /clear, /save, /fast, /slow\n")

chat_history = ""
TYPE_DELAY = 0.015

def type_out(text: str, delay: float):
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()

while True:
    try:
        user_input = input("You: ").strip()
    except EOFError:
        break
    
    if not user_input: continue
    if user_input.lower() == "/exit":
        print("Agent: Goodbye.")
        break
    if user_input.lower() == "/clear":
        chat_history = ""
        print("Agent: Memory cleared.")
        continue
    if user_input.lower() == "/save":
        with open("chat_log.txt", "w", encoding="utf-8") as f: f.write(chat_history)
        print("Agent: Chat saved.")
        continue
    if user_input.lower() == "/fast":
        TYPE_DELAY = 0.005
        print("Agent: Typing fast.")
        continue
    if user_input.lower() == "/slow":
        TYPE_DELAY = 0.03
        print("Agent: Typing slow.")
        continue

    response = generate_response(user_input)
    print("Agent: ", end="", flush=True)
    type_out(response, TYPE_DELAY)
    chat_history += f"User: {user_input}\nAgent: {response}\n"
