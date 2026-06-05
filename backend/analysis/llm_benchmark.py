import time
import requests
import threading
import pandas as pd
import psutil
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# CONFIG
# =========================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELS = ["llama3", "mistral"]

PROMPTS = [
    "Explain IIT KGP admission process",
    "What are hostel rules in IIT KGP?",
    "Explain course registration system in IIT"
]

LOAD_LEVELS = [1, 5, 10]

results = []

# =========================
# SYSTEM MONITOR
# =========================

def get_system_usage():
    cpu = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory().used / (1024 ** 3)  # GB
    return cpu, ram

# =========================
# MODEL QUERY
# =========================


def query_model(model, prompt):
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
        data = response.json()
        output = data.get("response", "")
    except:
        output = ""

    latency = end - start
    tokens = len(output.split())
    tps = tokens / latency if latency > 0 else 0

    cpu = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory().used / (1024 ** 3)

    return latency, tokens, tps, cpu, ram

# =========================
# LOAD TEST
# =========================

def load_test(model, prompt, users):
    latencies = []

    def worker():
        latency, _, _, _, _ = query_model(model, prompt)
        latencies.append(latency)

    threads = []
    start = time.time()

    for _ in range(users):
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    end = time.time()

    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    return avg_latency

# =========================
# MAIN BENCHMARK
# =========================

total_tasks = len(MODELS) * len(PROMPTS)
current_task = 0
start_time_global = time.time()

print("\n Starting Benchmark...\n")

for model in MODELS:
    for prompt in PROMPTS:
        current_task += 1

        print(f"\nTask {current_task}/{total_tasks}")
        print(f"Model: {model}")
        print(f"Prompt: {prompt[:50]}")

        # Single Query
        latency, tokens, tps, cpu, ram = query_model(model, prompt)

        print(f"   Latency: {latency:.2f}s | Tokens/sec: {tps:.2f}")
        print(f"   CPU: {cpu}% | RAM: {ram:.2f} GB")

        results.append({
            "Model": model,
            "Prompt": prompt[:30],
            "Users": 1,
            "Latency": latency,
            "Tokens": tokens,
            "Tokens/sec": tps,
            "CPU %": cpu,
            "RAM (GB)": ram
        })

        # Load Testing
        for users in LOAD_LEVELS:
            print(f" Load test: {users} users...")

            avg_latency = load_test(model, prompt, users)

            print(f"      Avg Latency: {avg_latency:.2f}s")

            results.append({
                "Model": model,
                "Prompt": prompt[:30],
                "Users": users,
                "Latency": avg_latency,
                "Tokens": None,
                "Tokens/sec": None,
                "CPU %": None,
                "RAM (GB)": None
            })

        # Time estimate
        elapsed = time.time() - start_time_global
        avg_time_per_task = elapsed / current_task
        remaining = avg_time_per_task * (total_tasks - current_task)

        print(f"  Estimated time left: {remaining:.2f}s")

# =========================
# SAVE RESULTS
# =========================

df = pd.DataFrame(results)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_file = f"benchmark_{timestamp}.csv"
df.to_csv(csv_file, index=False)

print("\n Benchmark Complete!")
print(f" Results saved to {csv_file}")

# =========================
# GRAPH 1: Latency vs Users
# =========================

plt.figure()

for model in MODELS:
    subset = df[df["Model"] == model]
    subset = subset[subset["Users"] > 0]

    plt.plot(subset["Users"], subset["Latency"], marker='o', label=model)

plt.xlabel("Users")
plt.ylabel("Latency (s)")
plt.title("Latency vs Users")
plt.legend()
plt.grid()

plt.savefig("latency_vs_users.png")
plt.show()

# =========================
# GRAPH 2: Tokens/sec
# =========================

plt.figure()

subset = df[df["Users"] == 1]

plt.bar(subset["Model"], subset["Tokens/sec"])

plt.xlabel("Model")
plt.ylabel("Tokens/sec")
plt.title("Model Speed Comparison")

plt.savefig("tokens_per_sec.png")
plt.show()

# =========================
# GRAPH 3: CPU Usage
# =========================

plt.figure()

plt.bar(subset["Model"], subset["CPU %"])

plt.xlabel("Model")
plt.ylabel("CPU %")
plt.title("CPU Usage Comparison")

plt.savefig("cpu_usage.png")
plt.show()