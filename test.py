import requests
import time
import statistics

URL = "http://127.0.0.1:8000/v1/guardrail"

session = requests.Session()
session.trust_env = False

PAYLOAD = {
    "context": (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It was constructed from 1887 to 1889."
    ),
    "response": (
        "The Eiffel Tower was built between 1887 and 1889 in Paris."
    ),
}

WARMUP_REQUESTS = 3
BENCHMARK_REQUESTS = 10
TIMEOUT_SECONDS = 30


def percentile(values, percentile_value):
    """
    Calculate percentile without requiring NumPy.
    """
    sorted_values = sorted(values)

    if not sorted_values:
        return 0

    index = (len(sorted_values) - 1) * percentile_value / 100
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)

    weight = index - lower

    return (
        sorted_values[lower] * (1 - weight)
        + sorted_values[upper] * weight
    )


def send_request():
    """
    Send one guardrail request and measure total client-side latency.
    """
    start = time.perf_counter()

    response = session.post(
        URL,
        json=PAYLOAD,
        timeout=TIMEOUT_SECONDS
    )

    end = time.perf_counter()

    client_latency_ms = (end - start) * 1000

    # Raise an exception for HTTP errors such as 400 or 500
    response.raise_for_status()

    result = response.json()

    return result, client_latency_ms


print("=" * 70)
print("INLINE GUARDRAIL LATENCY BENCHMARK")
print("=" * 70)


# ---------------------------------------------------
# 1. Check server
# ---------------------------------------------------

print("\nChecking server...")

try:
    response = session.post(
        URL,
        json=PAYLOAD,
        timeout=TIMEOUT_SECONDS
    )

    response.raise_for_status()

<<<<<<< HEAD
except session.exceptions.ConnectionError:
=======
except requests.exceptions.ConnectionError:
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)
    print("ERROR: Cannot connect to the guardrail server.")
    print("Make sure Uvicorn is running on port 8000.")
    exit(1)

<<<<<<< HEAD
except session.exceptions.RequestException as error:
=======
except requests.exceptions.RequestException as error:
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)
    print(f"ERROR: {error}")
    exit(1)


print("Server is reachable.")


# ---------------------------------------------------
# 2. Warm up model
# ---------------------------------------------------

print(f"\nWarming up with {WARMUP_REQUESTS} requests...")

for i in range(WARMUP_REQUESTS):

    try:
        result, latency = send_request()

        print(
            f"Warm-up {i + 1}: "
            f"{latency:.2f} ms"
        )

    except session.exceptions.RequestException as error:
        print(f"Warm-up failed: {error}")
        exit(1)


# ---------------------------------------------------
# 3. Benchmark
# ---------------------------------------------------

print(f"\nRunning {BENCHMARK_REQUESTS} benchmark requests...\n")

client_latencies = []
server_latencies = []
overheads = []

latest_result = None

for i in range(BENCHMARK_REQUESTS):

    try:
        result, client_latency = send_request()

    except session.exceptions.RequestException as error:
        print(f"Request {i + 1} failed: {error}")
        continue

    server_latency = result.get("latency_ms")

    if server_latency is None:
        print(
            f"Request {i + 1:02}: "
            f"Client = {client_latency:.2f} ms | "
            f"Server latency unavailable"
        )

        continue

    overhead = client_latency - server_latency

    client_latencies.append(client_latency)
    server_latencies.append(server_latency)
    overheads.append(overhead)

    latest_result = result

    print(
        f"Request {i + 1:02}: "
        f"Client = {client_latency:8.2f} ms | "
        f"Server = {server_latency:8.2f} ms | "
        f"Overhead = {overhead:8.2f} ms"
    )


# ---------------------------------------------------
# 4. Statistics
# ---------------------------------------------------

if not client_latencies:
    print("\nNo successful benchmark requests.")
    exit(1)


print("\n" + "=" * 70)
print("BENCHMARK SUMMARY")
print("=" * 70)

print(f"\nSuccessful requests: {len(client_latencies)}")

print("\nCLIENT / END-TO-END LATENCY")
print(f"Average : {statistics.mean(client_latencies):.2f} ms")
print(f"Median  : {statistics.median(client_latencies):.2f} ms")
print(f"P95     : {percentile(client_latencies, 95):.2f} ms")
print(f"Minimum : {min(client_latencies):.2f} ms")
print(f"Maximum : {max(client_latencies):.2f} ms")

print("\nSERVER / MODEL PIPELINE LATENCY")
print(f"Average : {statistics.mean(server_latencies):.2f} ms")
print(f"Median  : {statistics.median(server_latencies):.2f} ms")
print(f"P95     : {percentile(server_latencies, 95):.2f} ms")
print(f"Minimum : {min(server_latencies):.2f} ms")
print(f"Maximum : {max(server_latencies):.2f} ms")

print("\nCLIENT-SERVER OVERHEAD")
print(f"Average : {statistics.mean(overheads):.2f} ms")
print(f"Median  : {statistics.median(overheads):.2f} ms")
print(f"P95     : {percentile(overheads, 95):.2f} ms")


# ---------------------------------------------------
# 5. Latest verdict
# ---------------------------------------------------

print("\n" + "=" * 70)
print("LATEST GUARDRAIL RESULT")
print("=" * 70)

print(f"Verdict    : {latest_result.get('verdict')}")
print(f"Confidence : {latest_result.get('confidence')}")
<<<<<<< HEAD
print(f"Server time: {latest_result.get('latency_ms')} ms")
=======
print(f"Server time: {latest_result.get('latency_ms')} ms")
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)
