import subprocess
import os
import sys
import time
import signal
import socket
from ports_config import BACKEND_INSTANCES, GATEWAY_PORT, GATEWAY_HOST

processes = []

def is_port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def start_backend(node):
    print(f"[Cluster] Starting {node['name']} on port {node['port']}...")
    
    env = os.environ.copy()
    env["OLLAMA_API_KEY"] = node["api_key"]
    
    # We use 'uv run uvicorn' if possible, otherwise fallback to sys.executable
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--port", str(node["port"]), "--host", "127.0.0.1", "--no-access-log"]
    
    p = subprocess.Popen(cmd, env=env)
    return p

def start_gateway():
    print(f"[Cluster] Starting Gateway on port {GATEWAY_PORT}...")
    p = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "gateway:app", "--port", str(GATEWAY_PORT), "--host", GATEWAY_HOST]
    )
    return p

def cleanup(sig, frame):
    print("\n[Cluster] Shutting down cluster...")
    for p in processes:
        p.terminate()
    print("[Cluster] All processes terminated.")
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)

def main():
    print("="*60)
    print("IIT KGP Chatbot Cluster Orchestrator")
    print("="*60)

    # 1. Start Workers
    for node in BACKEND_INSTANCES:
        p = start_backend(node)
        processes.append(p)
    
    print("[Cluster] Waiting for workers to load models (this may take 30-60s)...")
    
    # Wait for all workers to be ready
    start_time = time.time()
    all_ready = False
    while time.time() - start_time < 120: # 2 minute timeout
        active_ports = [node['port'] for node in BACKEND_INSTANCES if is_port_open(node['port'])]
        if len(active_ports) == len(BACKEND_INSTANCES):
            all_ready = True
            break
        
        # Check if any process crashed while waiting
        for p in processes:
            if p.poll() is not None:
                print(f"[Cluster] Error: Worker process died with code {p.poll()} during startup.")
                cleanup(None, None)
        
        time.sleep(2)
        print(f"[Cluster] Still waiting... ({len(active_ports)}/{len(BACKEND_INSTANCES)} ready)")

    if not all_ready:
        print("[Cluster] Error: Workers failed to become ready in time.")
        cleanup(None, None)

    print("[Cluster] All workers are UP and LISTENING.")
    
    # 2. Start Gateway
    p_gateway = start_gateway()
    processes.append(p_gateway)

    print("\n[Cluster] Cluster is RUNNING.")
    print(f"[Cluster] Connect your frontend to: http://{GATEWAY_HOST}:{GATEWAY_PORT}\n")

    try:
        while True:
            time.sleep(1)
            for p in processes:
                if p.poll() is not None:
                    print(f"[Cluster] Warning: One of the processes died with exit code {p.poll()}")
                    cleanup(None, None)
    except KeyboardInterrupt:
        cleanup(None, None)

if __name__ == "__main__":
    main()
