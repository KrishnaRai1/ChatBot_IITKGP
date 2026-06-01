import time
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import psutil
from sentence_transformers import SentenceTransformer, util

CHATBOT_URL = "http://127.0.0.1:8000/query"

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
# QUERY CHATBOT
# =========================

def query_chatbot(question):
    start = time.time()

    try:
        res = requests.post(
            CHATBOT_URL,
            json={"degree": "UG", "question": question}
        )

        data = res.json()

        print("\nRAW API RESPONSE:")
        print(data)


        if isinstance(data, list):
            output = data[0]   

        elif isinstance(data, dict):
            output = data.get("response", "") or data.get("answer", "")

        else:
            output = str(data)

    except Exception as e:
        print("ERROR:", e)
        output = ""

    end = time.time()

    latency = end - start
    tokens = len(output.split())

    tps = tokens / latency if latency > 0 else 0

    cpu = psutil.cpu_percent(interval=0.2)
    ram = psutil.virtual_memory().used / (1024**3)

    return output, latency, tokens, tps, cpu, ram

# =========================
# EVALUATION
# =========================

def evaluate(pred, true):
    if len(pred.strip()) == 0:
        return 0.0, 1

    e1 = embed_model.encode(pred)
    e2 = embed_model.encode(true)

    sim = util.cos_sim(e1, e2).item()
    hall = 0 if sim > 0.7 else 1

    return sim, hall

# =========================
# MAIN LOOP
# =========================

results = []

print("\n CHATBOT + RAG EVALUATION\n")

for q, true in DATASET:
    print(f"\nQ: {q}")

    # First call
    output, latency, tokens, tps, cpu, ram = query_chatbot(q)

    print("\n--- RESPONSE ---")
    print(output if output else "EMPTY RESPONSE")

    sim, hall = evaluate(output, true)

    print(f"\nLatency: {latency:.2f}s")
    print(f"Tokens: {tokens}")
    print(f"TPS: {tps:.6f} (tokens/sec)")
    print(f"CPU: {cpu}% | RAM: {ram:.2f}GB")
    print(f"Similarity: {sim:.3f} | Hallucination: {hall}")

    # KV CACHE TEST (second call)
    print("\n[KV Cache Test - repeating same query]")
    _, latency2, _, _, _, _ = query_chatbot(q)

    print(f"First Latency: {latency:.2f}s | Second Latency: {latency2:.2f}s")

    results.append([
        q, output, latency, latency2, tokens, tps,
        cpu, ram, sim, hall
    ])

# =========================
# SAVE RESULTS
# =========================

df = pd.DataFrame(results, columns=[
    "Question", "Response",
    "Latency1", "Latency2",
    "Tokens", "TPS",
    "CPU %", "RAM (GB)",
    "Similarity", "Hallucination"
])

print("\n FINAL TABLE\n")
print(df)

df.to_csv("chatbot_full_results.csv", index=False)

# =========================
# GRAPHS
# =========================

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.hist(df["Latency1"], bins=5)
plt.title("Latency Distribution")

plt.subplot(2,2,2)
plt.hist(df["TPS"], bins=5)
plt.title("TPS Distribution")

plt.subplot(2,2,3)
plt.hist(df["Similarity"], bins=5)
plt.title("Similarity")

plt.subplot(2,2,4)
plt.hist(df["Hallucination"], bins=2)
plt.title("Hallucination")

plt.tight_layout()
plt.savefig("overall_analysis.png")

# KV cache graph
plt.figure()
plt.plot(df["Latency1"], label="First Call")
plt.plot(df["Latency2"], label="Second Call (Cache)")
plt.legend()
plt.title("KV Cache Effect")
plt.savefig("kv_cache.png")

print("\n All results saved + graphs generated")





# import time
# import requests
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import psutil
# from sentence_transformers import SentenceTransformer, util

# # =========================
# # CONFIG
# # =========================

# CHATBOT_URL = "http://127.0.0.1:8000/query"

# # 40 QUESTIONS (REALISTIC)
# DATASET = [
#     ("What is IIT KGP admission process?", "Admission is through JEE Advanced."),
#     ("What are hostel rules?", "Students must follow discipline and timing rules."),
#     ("What is ERP system?", "ERP is academic portal."),
#     ("What is CGPA?", "CGPA measures academic performance."),
#     ("What is GPA?", "GPA is grade point average."),
#     ("What is placement process?", "Placement is company recruitment."),
#     ("What is internship?", "Internship is industry experience."),
#     ("How to register courses?", "Courses are registered at semester start."),
#     ("What is add-drop period?", "Courses can be modified during add-drop."),
#     ("What is mid-sem exam?", "Mid-sem exams are in middle of semester."),
#     ("What is end-sem exam?", "End-sem exams are final exams."),
#     ("What is grading system?", "Grades include A, B, C."),
#     ("What is attendance rule?", "Students must attend classes."),
#     ("What is credit system?", "Courses carry credits."),
#     ("What is minor degree?", "Minor is additional specialization."),
#     ("What is major degree?", "Major is main field."),
#     ("What are electives?", "Electives are optional courses."),
#     ("What are compulsory courses?", "Compulsory courses are mandatory."),
#     ("What is fee structure?", "Fees include tuition and hostel."),
#     ("What is scholarship?", "Scholarships provide financial aid."),
#     ("What is ragging policy?", "Ragging is prohibited."),
#     ("What is library system?", "Library provides books."),
#     ("What is lab work?", "Labs give practical experience."),
#     ("What is mess system?", "Mess provides food."),
#     ("What is health center?", "Health center provides care."),
#     ("What is WiFi facility?", "WiFi is available."),
#     ("What is sports facility?", "Sports facilities available."),
#     ("What is transport facility?", "Transport available."),
#     ("What is alumni network?", "Alumni connect graduates."),
#     ("What is research work?", "Students engage in research."),
#     ("What is thesis?", "Thesis is final project."),
#     ("What is semester system?", "Year divided into semesters."),
#     ("What is semester break?", "Semester break is holiday."),
#     ("What is summer training?", "Summer training is internship."),
#     ("What is exchange program?", "Exchange allows study abroad."),
#     ("What is dean office?", "Dean handles academics."),
#     ("What is registrar?", "Registrar manages admin."),
#     ("What is attendance shortage?", "Low attendance leads to penalty."),
#     ("What is course structure?", "Courses define curriculum."),
#     ("What is academic calendar?", "Calendar defines academic schedule.")
# ]

# embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# # =========================
# # QUERY CHATBOT
# # =========================

# def query_chatbot(question):
#     start = time.time()

#     res = requests.post(
#         CHATBOT_URL,
#         json={"degree": "UG", "question": question}
#     )

#     end = time.time()

#     try:
#         output = res.json().get("response", "")
#     except:
#         output = ""

#     latency = end - start
#     tokens = len(output.split())
#     tps = tokens / latency if latency > 0 else 0

#     cpu = psutil.cpu_percent(interval=0.3)
#     ram = psutil.virtual_memory().used / (1024**3)

#     return output, latency, tokens, tps, cpu, ram

# # =========================
# # EVALUATION
# # =========================

# def evaluate(pred, true):
#     e1 = embed_model.encode(pred)
#     e2 = embed_model.encode(true)

#     sim = util.cos_sim(e1, e2).item()
#     hall = 0 if sim > 0.7 else 1

#     return sim, hall

# # =========================
# # MAIN LOOP
# # =========================

# results = []

# print("\n Running FULL CHATBOT + RAG Evaluation...\n")

# for q, true in DATASET:
#     print(f"\nQ: {q}")

#     output, latency, tokens, tps, cpu, ram = query_chatbot(q)
#     sim, hall = evaluate(output, true)

#     print(f"Latency: {latency:.2f}s | TPS: {tps:.2f}")
#     print(f"CPU: {cpu}% | RAM: {ram:.2f}GB")
#     print(f"Similarity: {sim:.2f} | Hallucination: {hall}")

#     results.append([q, latency, tokens, tps, cpu, ram, sim, hall])

# # =========================
# # DATAFRAME
# # =========================

# df = pd.DataFrame(results, columns=[
#     "Question", "Latency", "Tokens", "TPS",
#     "CPU %", "RAM (GB)", "Similarity", "Hallucination"
# ])
# print(df)
# df.to_csv("chatbot_full_results.csv", index=False)

# # =========================
# # GRAPHS
# # =========================

# plt.figure(figsize=(12,8))

# # Latency
# plt.subplot(2,2,1)
# plt.hist(df["Latency"], bins=10)
# plt.title("Latency Distribution")

# # TPS
# plt.subplot(2,2,2)
# plt.hist(df["TPS"], bins=10)
# plt.title("Tokens/sec Distribution")

# # Similarity
# plt.subplot(2,2,3)
# plt.hist(df["Similarity"], bins=10)
# plt.title("Accuracy (Similarity)")

# # Hallucination
# plt.subplot(2,2,4)
# plt.hist(df["Hallucination"], bins=2)
# plt.title("Hallucination Count")

# plt.tight_layout()
# plt.savefig("overall_analysis.png")

# # CPU & RAM
# df[["CPU %", "RAM (GB)"]].plot(kind="box", title="Resource Usage")
# plt.savefig("resource_usage.png")

# print("\n Results + graphs saved")