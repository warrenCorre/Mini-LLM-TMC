import os
import sys
import time
import re
import torch
from pathlib import Path
from model import MiniGPT
import numpy as np

# =========================
# TF-IDF Intelligence Layer
# =========================
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could", 
    "did", "do", "does", "doing", "for", "from", "have", "has", "had", "having", 
    "i", "if", "in", "into", "is", "it", "its", "me", "of", "on", "or", "should", 
    "tell", "the", "this", "to", "was", "we", "were", "what", "with", "would", "you",
    "so", "of", "about", "the", "is", "what", "do", "does"
}

SYNONYMS = {
    "intentions": "goal",
    "intention": "goal",
    "pure": "goal",
    "aims": "vision",
    "aspirations": "vision",
    "future": "vision",
    "purpose": "mission",
    "prepare": "mission",
    "belief": "philosophy",
    "believe": "philosophy",
    "motto": "slogan",
    "tagline": "slogan",
    "catchphrase": "slogan",
}

def tokenize(text: str):
    normalized = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    words = normalized.split()
    processed = []
    for w in words:
        word = SYNONYMS.get(w, w)
        if word not in STOP_WORDS:
            processed.append(word)
    return processed

def load_knowledge_base():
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

def build_tfidf_model(kb):
    documents = [q for q, _ in kb]
    tokenized_docs = [tokenize(doc) for doc in documents]
    vocab_set = set()
    for tokens in tokenized_docs:
        vocab_set.update(tokens)
    vocab = sorted(list(vocab_set))
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    N = len(documents)
    df = np.zeros(len(vocab))
    for tokens in tokenized_docs:
        unique_tokens = set(tokens)
        for t in unique_tokens:
            df[word_to_idx[t]] += 1
    idf = np.log((1 + N) / (1 + df)) + 1
    tfidf_matrix = np.zeros((N, len(vocab)))
    for i, tokens in enumerate(tokenized_docs):
        for t in tokens:
            tfidf_matrix[i, word_to_idx[t]] += 1
        tfidf_matrix[i] *= idf
        norm = np.linalg.norm(tfidf_matrix[i])
        if norm > 0:
            tfidf_matrix[i] /= norm
    return vocab, word_to_idx, idf, tfidf_matrix

# Precompute TF-IDF
VOCAB, WORD_TO_IDX, IDF, TFIDF_MATRIX = build_tfidf_model(KNOWLEDGE_BASE)

def query_tfidf(query: str):
    tokens = tokenize(query)
    query_vec = np.zeros(len(VOCAB))
    for t in tokens:
        if t in WORD_TO_IDX:
            query_vec[WORD_TO_IDX[t]] += 1
    query_vec *= IDF
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm
    else:
        return np.zeros(len(KNOWLEDGE_BASE))
    return np.dot(TFIDF_MATRIX, query_vec)

# =========================
# Device & Model Loading
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = torch.load("checkpoints/mini_llm.pt", map_location=device)
stoi, itos, vocab_size, config = checkpoint["stoi"], checkpoint["itos"], checkpoint["vocab_size"], checkpoint["config"]

model = MiniGPT(
    vocab_size=vocab_size, n_embd=config["n_embd"], block_size=config["block_size"],
    n_head=config["n_head"], n_layer=config["n_layer"], dropout=config["dropout"]
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# Core Logic
# =========================
def generate_response(prompt: str) -> str:
    # 1. Try TF-IDF Similarity
    sims = query_tfidf(prompt)
    best_idx = np.argmax(sims)
    best_score = sims[best_idx]
    
    # Threshold for considering a match "good enough"
    if best_score > 0.3:
        return KNOWLEDGE_BASE[best_idx][1]

    # 2. Scope check for TMC mentions
    normalized = prompt.lower()
    if "tmc" in normalized or "trinidad municipal college" in normalized:
        return "I can answer questions about TMC's Vision, Mission, Goal, Philosophy, and Slogan. Please ask about one of these topics."

    return "I can only answer questions about TMC's Vision, Mission, Goal, Philosophy, and Slogan. Please ask about one of these topics."

# =========================
# Interface
# =========================
print("\nMini LLM Agent (Smart TF-IDF Enabled)")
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
    if user_input.lower() == "/exit": break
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
