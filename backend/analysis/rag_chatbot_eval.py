import time
import requests
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import numpy as np

# =========================
# CONFIG
# =========================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELS = ["llama3", "mistral"]

# Ground truth dataset (VERY IMPORTANT)
DATASET = [
    {
        "question": "What is IIT KGP admission process?",
        "context": "Admission to IIT KGP is through JEE Advanced.",
        "answer": "Admission is through JEE Advanced."
    },
    {
        "question": "What are hostel rules in IIT KGP?",
        "context": "Students must follow hostel discipline and timing rules.",
        "answer": "Students must follow discipline and timing rules."
    },
    {
        "question": "What is course registration system?",
        "context": "Students register courses at the beginning of semester.",
        "answer": "Course registration happens at semester start."
    }
]

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# HELPER FUNCTIONS
# =========================

def query_ollama(model, prompt):
    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )

    end = time.time()

    try:
        output = response.json()["response"]
    except:
        output = ""

    latency = end - start
    tokens = len(output.split())
    tps = tokens / latency if latency > 0 else 0

    return output, latency, tokens, tps


# =========================
# RAG RETRIEVAL
# =========================

def retrieve_context(question):
    contexts = [item["context"] for item in DATASET]

    q_emb = embed_model.encode(question)
    c_emb = embed_model.encode(contexts)

    scores = util.cos_sim(q_emb, c_emb)[0]
    best_idx = int(np.argmax(scores))

    return contexts[best_idx], scores[best_idx].item()


# =========================
# QUALITY METRICS
# =========================

def evaluate_answer(pred, true):
    emb1 = embed_model.encode(pred)
    emb2 = embed_model.encode(true)

    similarity = util.cos_sim(emb1, emb2).item()

    # hallucination (simple check)
    hallucination = 0 if similarity > 0.7 else 1

    return similarity, hallucination


# =========================
# MAIN EVALUATION
# =========================

results = []

print("\n Starting RAG + Chatbot Evaluation...\n")

for model in MODELS:
    print(f"\n Testing Model: {model}")

    for item in DATASET:
        question = item["question"]
        true_answer = item["answer"]

        print(f"\nQ: {question}")

        # -------- WITHOUT RAG --------
        prompt_no_rag = question

        output1, latency1, tokens1, tps1 = query_ollama(model, prompt_no_rag)

        sim1, hall1 = evaluate_answer(output1, true_answer)

        # -------- WITH RAG --------
        context, retrieval_score = retrieve_context(question)

        prompt_rag = f"""
        Context: {context}
        Question: {question}
        Answer:
        """

        output2, latency2, tokens2, tps2 = query_ollama(model, prompt_rag)

        sim2, hall2 = evaluate_answer(output2, true_answer)

        # -------- STORE RESULTS --------
        results.append({
            "Model": model,
            "Question": question,
            "Mode": "No RAG",
            "Latency": latency1,
            "Tokens/sec": tps1,
            "Similarity": sim1,
            "Hallucination": hall1
        })

        results.append({
            "Model": model,
            "Question": question,
            "Mode": "RAG",
            "Latency": latency2,
            "Tokens/sec": tps2,
            "Similarity": sim2,
            "Hallucination": hall2,
            "Retrieval Score": retrieval_score
        })

        print(f"   No RAG → Sim: {sim1:.2f}, Hallucination: {hall1}")
        print(f"   RAG → Sim: {sim2:.2f}, Hallucination: {hall2}")

# =========================
# RESULTS TABLE
# =========================

df = pd.DataFrame(results)

print("\n FINAL RESULTS:\n")
print(df)

df.to_csv("rag_chatbot_results.csv", index=False)

print("\n Results saved to rag_chatbot_results.csv")