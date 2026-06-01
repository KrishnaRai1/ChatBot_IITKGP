import time
import requests
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import numpy as np
import matplotlib.pyplot as plt
import psutil

# =========================
# CONFIG
# =========================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELS = ["llama3", "mistral"]

# =========================
# DATASET (~40)
# =========================

DATASET = [
    (
        "What is the admission process for IIT Kharagpur?",
        "Admission to IIT Kharagpur for undergraduate programs is conducted through the JEE Advanced examination. Students must first qualify JEE Main to be eligible for JEE Advanced. Based on their rank in JEE Advanced, they participate in JoSAA counseling where seats are allocated."
    ),
    (
        "What are the hostel rules at IIT Kharagpur?",
        "Students residing in hostels at IIT Kharagpur are expected to follow discipline, maintain cleanliness, and adhere to hostel timings. Ragging is strictly prohibited, and any violation of rules can lead to strict disciplinary action."
    ),
    (
        "How does course registration work at IIT Kharagpur?",
        "Course registration at IIT Kharagpur is done through the ERP portal at the beginning of each semester. Students select courses based on their curriculum, and can modify their choices during the add-drop period."
    ),
    (
        "What is CGPA and how is it calculated?",
        "CGPA stands for Cumulative Grade Point Average and represents a student’s academic performance. It is calculated based on the grades obtained in all courses, weighted by their respective credits."
    ),
    (
        "What is the placement process at IIT Kharagpur?",
        "The placement process is managed by the Career Development Centre (CDC). Companies visit campus, conduct tests and interviews, and select students based on their performance. Students can apply to multiple companies during the placement season."
    ),
    (
        "What facilities are available in IIT Kharagpur hostels?",
        "Hostels at IIT Kharagpur provide facilities such as internet access, mess services, common rooms, study areas, and sports facilities. Each hostel also has its own student committees and activities."
    ),
    (
        "What is the ERP system used in IIT Kharagpur?",
        "ERP is the Enterprise Resource Planning portal used by IIT Kharagpur students and faculty. It is used for course registration, grade viewing, attendance tracking, fee payment, and academic management."
    ),
    (
        "What is the add-drop period?",
        "The add-drop period is a time window at the start of a semester during which students can add or drop courses. This allows flexibility in adjusting academic workload and course selection."
    ),
    (
        "What is the grading system followed at IIT Kharagpur?",
        "IIT Kharagpur follows a letter grading system with grades such as A, B, C, D, and F. Each grade corresponds to a grade point, which is used in calculating GPA and CGPA."
    ),
    (
        "What are electives and compulsory courses?",
        "Compulsory courses are mandatory subjects required for completing a degree, while electives are optional courses that students can choose based on their interests or specialization."
    ),
    (
        "What internship opportunities are available for IIT Kharagpur students?",
        "Students at IIT Kharagpur can pursue internships through campus placements, company applications, or research opportunities. Internships are usually undertaken during summer or winter breaks."
    ),
    (
        "What is the attendance policy at IIT Kharagpur?",
        "Students are required to maintain regular attendance in classes. Low attendance may lead to penalties such as debarment from exams or grade reduction, depending on institute policies."
    ),
    (
        "What is the fee structure at IIT Kharagpur?",
        "The fee structure includes tuition fees, hostel fees, mess charges, and other academic fees. Scholarships and fee waivers are available for eligible students based on financial conditions."
    ),
    (
        "What is the role of the Dean at IIT Kharagpur?",
        "The Dean at IIT Kharagpur oversees academic activities, student affairs, and administrative functions. Different deans handle different areas such as academics, student welfare, and research."
    ),
    (
        "What is the role of the Registrar?",
        "The Registrar is responsible for administrative management, official records, documentation, and coordination between different departments within the institute."
    ),
    (
        "What research opportunities are available for students?",
        "Students can participate in research projects under faculty guidance, work in laboratories, or pursue thesis work in their final year. IIT Kharagpur encourages innovation and research."
    ),
    (
        "What is a thesis or final year project?",
        "A thesis or final year project is a research-based project undertaken by students in their final year. It involves applying theoretical knowledge to solve real-world problems."
    ),
    (
        "What extracurricular activities are available at IIT Kharagpur?",
        "Students can participate in clubs, societies, technical groups, cultural activities, and sports. The institute hosts major festivals like Spring Fest and Kshitij."
    ),
    (
        "What facilities are available on campus for health and wellness?",
        "IIT Kharagpur has a health center that provides medical consultation, emergency care, and basic healthcare services for students and staff."
    ),
    (
        "What is the academic calendar at IIT Kharagpur?",
        "The academic calendar defines important dates such as semester start, exams, holidays, and registration periods. It is released before the start of each academic year."
    )
]

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# FUNCTIONS
# =========================

def query(model, prompt):
    start = time.time()

    res = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False}
    )

    end = time.time()

    try:
        out = res.json()["response"]
    except:
        out = ""

    latency = end - start
    tokens = len(out.split())
    tps = tokens / latency if latency > 0 else 0

    cpu = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory().used / (1024**3)

    return out, latency, tokens, tps, cpu, ram


def retrieve(question):
    contexts = [d["context"] for d in DATASET]

    q_emb = embed_model.encode(question)
    c_emb = embed_model.encode(contexts)

    scores = util.cos_sim(q_emb, c_emb)[0]
    idx = int(np.argmax(scores))

    return contexts[idx], scores[idx].item()


def evaluate(pred, true):
    e1 = embed_model.encode(pred)
    e2 = embed_model.encode(true)

    sim = util.cos_sim(e1, e2).item()
    hall = 0 if sim > 0.7 else 1

    return sim, hall

# =========================
# MAIN LOOP
# =========================

results = []

print(" Running Full Evaluation...\n")

for model in MODELS:
    print(f"\n🔹 Model: {model}")

    for data in DATASET:
        q = data["question"]
        true = data["answer"]

        # No RAG
        out1, lat1, tok1, tps1, cpu1, ram1 = query(model, q)
        sim1, hall1 = evaluate(out1, true)

        # RAG
        ctx, score = retrieve(q)
        prompt = f"Context: {ctx}\nQuestion: {q}\nAnswer:"
        out2, lat2, tok2, tps2, cpu2, ram2 = query(model, prompt)
        sim2, hall2 = evaluate(out2, true)

        results.append([model, "NoRAG", lat1, tok1, tps1, cpu1, ram1, sim1, hall1])
        results.append([model, "RAG", lat2, tok2, tps2, cpu2, ram2, sim2, hall2])

df = pd.DataFrame(results, columns=[
    "Model", "Mode", "Latency", "Tokens", "TPS",
    "CPU %", "RAM (GB)", "Similarity", "Hallucination"
])

print(df.head())

# =========================
# GRAPHS
# =========================

def plot_metric(metric, title, filename):
    df.groupby(["Model", "Mode"])[metric].mean().unstack().plot(kind="bar")
    plt.title(title)
    plt.savefig(filename)
    plt.clf()

plot_metric("Latency", "Latency Comparison", "latency.png")
plot_metric("TPS", "Tokens/sec Comparison", "tps.png")
plot_metric("Similarity", "Accuracy (RAG vs NoRAG)", "similarity.png")
plot_metric("Hallucination", "Hallucination Rate", "hallucination.png")
plot_metric("CPU %", "CPU Usage", "cpu.png")
plot_metric("RAM (GB)", "RAM Usage", "ram.png")

# =========================
# SAVE
# =========================

df.to_csv("final_results.csv", index=False)
print("\n Results saved to final_results.csv")