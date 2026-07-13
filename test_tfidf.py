import re
import numpy as np
from pathlib import Path

# Expanded stop words to reduce noise
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could", 
    "did", "do", "does", "doing", "for", "from", "have", "has", "had", "having", 
    "i", "if", "in", "into", "is", "it", "its", "me", "of", "on", "or", "should", 
    "tell", "the", "this", "to", "was", "we", "were", "what", "with", "would", "you",
    "so", "of", "about", "the", "is", "what", "do", "does"
}

# Synonyms mapping to normalize different wordings to "topic seeds"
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
    "philosophy": "philosophy",
    "vision": "vision",
    "mission": "mission",
    "goal": "goal",
    "slogan": "slogan",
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

vocab, word_to_idx, idf, tfidf_matrix = build_tfidf_model(KNOWLEDGE_BASE)

def query_tfidf(query: str):
    tokens = tokenize(query)
    query_vec = np.zeros(len(vocab))
    for t in tokens:
        if t in word_to_idx:
            query_vec[word_to_idx[t]] += 1
    query_vec *= idf
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm
    else:
        return np.zeros(len(KNOWLEDGE_BASE))
        
    similarities = np.dot(tfidf_matrix, query_vec)
    return similarities

test_queries = [
    "Okay, so what's TMC's pure intentions?",
    "What is the vision of TMC?",
    "TMC",
    "Slogan",
    "How do we prepare students for jobs?",
    "What does the college believe in?",
    "What is the weather today?"
]

print("--- Smart TF-IDF Test Results ---")
for q in test_queries:
    sims = query_tfidf(q)
    best_idx = np.argmax(sims)
    best_score = sims[best_idx]
    best_q = KNOWLEDGE_BASE[best_idx][0]
    print(f"Query: {q!r}")
    print(f"  Best Match: {best_q!r}")
    print(f"  Similarity: {best_score:.4f}")
    print()
