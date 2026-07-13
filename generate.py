import torch
from model import MiniGPT
from sentence_transformers import SentenceTransformer, util
from pathlib import Path
import sys

# =========================
# RAG Intelligence Layer
# =========================
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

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
            entries.append({"topic": current_topic, "question": current_question, "answer": line.removeprefix("Answer: ").strip()})
            current_question = None
            current_topic = None
    return entries

KNOWLEDGE_BASE = load_knowledge_base()
QUESTION_TEXTS = [entry["question"] for entry in KNOWLEDGE_BASE]
QUESTION_EMBEDDINGS = semantic_model.encode(QUESTION_TEXTS, convert_to_tensor=True)
TOPICS_STRING = ", ".join(sorted(list(set([entry["topic"] for entry in KNOWLEDGE_BASE]))))

def generate_rag_response(prompt: str) -> str:
    prompt_embedding = semantic_model.encode(prompt, convert_to_tensor=True)
    cosine_scores = util.cos_sim(prompt_embedding, QUESTION_EMBEDDINGS)[0]
    best_idx = torch.argmax(cosine_scores).item()
    best_score = cosine_scores[best_idx].item()
    
    if best_score > 0.65:
        return KNOWLEDGE_BASE[best_idx]["answer"]
    
    normalized = prompt.lower()
    if "tmc" in normalized or "trinidad municipal college" in normalized or best_score > 0.4:
        return f"I see you are asking about TMC. I can provide verified information regarding: {TOPICS_STRING}. Could you be more specific?"

    return f"I can only answer questions regarding {TOPICS_STRING}. Please stay on topic."

# =========================
# Model Loading
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = "checkpoints/mini_llm.pt"

if not Path(checkpoint_path).exists():
    print(f"Error: Checkpoint not found at {checkpoint_path}.")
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
# Execution
# =========================
prompt = input("Enter prompt: ").strip()

if prompt:
    # Use the RAG brain first for reliability
    response = generate_rag_response(prompt)
    print("\n=== RELIABLE RESPONSE ===\n")
    print(response)
    
    # Optional: Show what the raw model thinks (for comparison)
    show_raw = input("\nWould you like to see the raw (unfiltered) model output? (y/n): ").lower()
    if show_raw == 'y':
        try:
            encoded = [stoi[c] for c in prompt if c in stoi][-config["block_size"]:]
            context = torch.tensor([encoded], dtype=torch.long, device=device)
            generated = model.generate(context, max_new_tokens=100, temperature=0.9)[0].tolist()
            print("\n=== RAW GENERATION (Unverified) ===\n")
            print("".join([itos[i] for i in generated]))
        except Exception as e:
            print(f"Raw generation failed: {e}")
else:
    print("No prompt provided.")
