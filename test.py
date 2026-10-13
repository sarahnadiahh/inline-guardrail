# test.py
import requests
import time

url = "http://localhost:8000/v1/guardrail"
payload = {
    "context": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was constructed from 1887 to 1889.",
    "response": "The Eiffel Tower was built between 1887 and 1889 in Paris."
}

print("Warming up server...")
requests.post(url, json=payload)

print("Running 10 benchmark requests...")
latencies = []
for _ in range(10):
    start = time.perf_counter()
    res = requests.post(url, json=payload).json()
    end = time.perf_counter()
    latencies.append((end - start) * 1000)

avg_latency = sum(latencies) / len(latencies)
print(f"Average Local API Latency: {avg_latency:.2f} ms")
print(f"Latest Server Verdict: {res}")
