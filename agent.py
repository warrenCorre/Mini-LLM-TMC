import os
import sys
import time
import re
from difflib import get_close_matches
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

KNOWN_TERMS = {
    "vision", "mission", "goal", "philosophy", "slogan",
    "individual", "child", "professional", "leadership",
    "education", "workplaces", "employable", "competent",
    "creator", "created", "model", "name", "called", "made",
}


def normalize_for_matching(text: str) -> str:
    """Correct small typos only when they closely match an approved term."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    normalized_words = []

    for word in words:
        if len(word) >= 4:
            match = get_close_matches(word, KNOWN_TERMS, n=1, cutoff=0.78)
            normalized_words.append(match[0] if match else word)
        else:
            normalized_words.append(word)

    return " ".join(normalized_words)


def best_knowledge_match(text: str):
    """Find the closest approved question or answer for the supplied text."""
    embedding = semantic_model.encode(normalize_for_matching(text), convert_to_tensor=True)
    scores = util.cos_sim(embedding, ALL_EMBEDDINGS)[0]
    index = torch.argmax(scores).item()
    return SAMPLE_METADATA[index], scores[index].item()


def generate_response(prompt: str) -> str:
    normalized = normalize_for_matching(prompt)
    
    # SMART FIX: Extract quoted text and detect "where belong" BEFORE any topic validation
    quoted_parts = re.findall(r'[""](.*?)[""]', prompt)
    has_quoted_text = bool(quoted_parts)
    
    # Check if this is a "where does this belong" type question with MORE flexible patterns
    where_belong_patterns = [
        r"where.*(?:belong|fit|locate|place|put|find|assign|classify|categorize)",
        r"which.*(?:part|section|topic|category|area|group|division).*this",
        r"what.*(?:part|section|topic|category|area|group|division).*this",
        r"where.*(?:from|come from|originate)",
        r"(?:locate|find|place|put)\s+this",
        r"this.*(?:belongs?|fits?|go(?:es)?)\s+(?:to|in|under)",
        r"(?:tell|show|inform)\s+me\s+where",
        r"identify\s+(?:where|which|what)\s+.*belongs?",
    ]
    
    # Check with normalized text for better matching
    is_location_question = any(re.search(pattern, normalized) for pattern in where_belong_patterns)
    
    # Also check if there's quoted text with question-like structure
    if has_quoted_text and not is_location_question:
        # Check if the user seems to be asking about the quoted text
        question_indicators = [
            r"what\s+about",
            r"where",
            r"which",
            r"how\s+about",
            r"this\s+(?:one|line|text|sentence|phrase)",
            r"(?:identify|classify|categorize|locate|find)",
        ]
        if any(re.search(pattern, normalized) for pattern in question_indicators):
            is_location_question = True
    
    # If someone is asking where something belongs AND provided quoted text
    if is_location_question and has_quoted_text:
        quoted_text = quoted_parts[-1].strip()
        quoted_lower = quoted_text.lower()
        
        # Normalize the quoted text for better matching
        quoted_normalized = normalize_for_matching(quoted_text)
        
        # Search through ALL knowledge base entries
        best_match = None
        best_score = 0
        
        for entry in KNOWLEDGE_BASE:
            # Check exact match in answers
            if quoted_lower in entry["answer"].lower():
                best_match = entry
                best_score = 1.0
                break
            
            # Check normalized match in answers
            answer_normalized = normalize_for_matching(entry["answer"])
            if quoted_normalized in answer_normalized:
                if 0.9 > best_score:
                    best_match = entry
                    best_score = 0.9
            
            # Check word overlap for partial matches
            quoted_words = set(quoted_normalized.split())
            answer_words = set(answer_normalized.split())
            overlap = len(quoted_words & answer_words) / len(quoted_words) if quoted_words else 0
            if overlap > 0.7 and overlap > best_score:
                best_match = entry
                best_score = overlap
        
        if best_match and best_score > 0.6:
            return f"That line belongs to the {best_match['topic']}."
        
        # If not found in answers, try questions
        for entry in KNOWLEDGE_BASE:
            if quoted_lower in entry["question"].lower():
                best_match = entry
                break
        
        if best_match:
            return f"That line belongs to the {best_match['topic']}."
        
        # Use semantic search as final fallback
        meta, semantic_score = best_knowledge_match(quoted_text)
        if semantic_score > 0.25:
            return f"That line most likely belongs to the {KNOWLEDGE_BASE[meta['index']]['topic']}."
        else:
            return "I couldn't find that exact text in TMC's information. Could you provide more context?"

    # Rest of original validation logic...
    uppercase_acronyms = {
        acronym.lower()
        for acronym in re.findall(r"\b[A-Z]{2,6}\b", prompt)
        if acronym.lower() != "tmc"
    }
    label_match = re.search(
        r"\b([a-z]{2,12})(?:'s)?\s+(vision|mission|goal|philosophy|slogan|history|recognition|enrollment|programs?|achievement|access|courses?|admission)\b",
        normalized,
    )
    neutral_labels = {
        "what", "the", "our", "its", "your", "this", "their",
        "brief", "short", "complete", "early", "recent", "current",
    }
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
        return f"I am a specialized TMC assistant. I can only answer questions regarding {TOPICS_STRING}. Please stay on topic."

    short_prompt_terms = set(normalized.split())
    supported_short_terms = {
        "tmc", "vision", "mission", "goal", "philosophy", "slogan",
        "model", "name", "called", "creator", "created", "made",
    }
    if len(short_prompt_terms) <= 2 and not short_prompt_terms.intersection(supported_short_terms):
        return f"I am a specialized TMC assistant. I can only answer questions regarding {TOPICS_STRING}. Please stay on topic."

    # Exact approved questions check
    for entry in KNOWLEDGE_BASE:
        if normalized.strip() == normalize_for_matching(entry["question"]).strip():
            return entry["answer"]

    # Semantic matching for regular questions
    meta, best_score = best_knowledge_match(prompt)
    kb_idx = meta["index"]

    if best_score > 0.60:
        return KNOWLEDGE_BASE[kb_idx]["answer"]
            
    if best_score > 0.40:
        return KNOWLEDGE_BASE[kb_idx]["answer"]

    if "tmc" in normalized or "trinidad municipal college" in normalized or best_score > 0.30:
        return f"I see you are asking about TMC. I can specifically provide verified information regarding: {TOPICS_STRING}. Could you please rephrase your question?"

    return f"I am a specialized TMC assistant. I can only answer questions regarding {TOPICS_STRING}. Please stay on topic."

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