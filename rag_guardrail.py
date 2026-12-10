import os
import time
import requests

GUARDRAIL_URL = "http://localhost:8000/v1/guardrail"

# Sample RAG knowledge base (replace with your vector DB / document store)
KNOWLEDGE_BASE = [
    {
        "id": "doc_1",
        "text": (
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
            "in Paris, France. It was constructed from 1887 to 1889 as the centerpiece "
            "of the 1889 World's Fair and stands 330 meters tall."
        ),
    },
    {
        "id": "doc_2",
        "text": (
            "Korea University was founded in 1905 as Bosung College by Lee Yong-ik. "
            "Its main Anam Campus is located in Seongbuk-gu, Seoul, South Korea."
        ),
    },
    {
        "id": "doc_3",
        "text": (
            "ONNX Runtime INT8 dynamic quantization converts FP32 linear weights to 8-bit "
            "integers, reducing model size by roughly 4x and accelerating CPU inference."
        ),
    },
]


def retrieve_context(query: str) -> str:
    """Simple lexical overlap retriever returning the top matching passage."""
    query_tokens = set(query.lower().replace("?", "").split())
    best_doc = max(
        KNOWLEDGE_BASE,
        key=lambda d: len(query_tokens & set(d["text"].lower().split())),
    )
    return best_doc["text"]


def generate_candidate(
    query: str,
    context: str,
    provider: str = "mock",
    strict_retry: bool = False,
    simulate_hallucination: bool = False,
) -> str:
    """
    Generate a self-contained factual claim for evidence-to-claim NLI.
    The verifier receives context and response, not the user's question.
    Mock retries are scripted demonstrations, not an LLM correcting itself.
    """
    if provider == "mock":
        if simulate_hallucination and not strict_retry:
            return "The Eiffel Tower was constructed in Berlin in 1920."
        if "eiffel" in query.lower():
            return "The Eiffel Tower was constructed from 1887 to 1889."
        if "korea university" in query.lower():
            return "Korea University was founded in 1905."
        return "Insufficient context"

    system_rule = (
        "Answer the user question using ONLY facts explicitly stated in the Context. "
        "Reply with a concise, complete sentence that names the subject and states "
        "the requested fact. Do not return a bare date, name, or number. "
        "If the answer is not in the Context, reply 'Insufficient context'."
    )
    if strict_retry:
        system_rule += " STRICT MODE: Do NOT extrapolate or guess any dates, names, or numbers."

    prompt = f"{system_rule}\n\nContext: {context}\nQuestion: {query}\nAnswer:"

    if provider == "gemini":
        from google import genai  # pip install google-genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        res = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        return res.text.strip()

    if provider == "openai":
        from openai import OpenAI  # pip install openai

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return res.choices[0].message.content.strip()

    raise ValueError(f"Unsupported provider: {provider}")


def check_guardrail(context: str, response: str) -> dict:
    """Calls the containerized ONNX guardrail service."""
    res = requests.post(
        GUARDRAIL_URL,
        json={"context": context, "response": response},
        timeout=10,
    )
    res.raise_for_status()
    return res.json()


def guarded_rag_pipeline(
    query: str,
    provider: str = "mock",
    simulate_hallucination: bool = False,
    max_retries: int = 1,
) -> dict:
    """End-to-end Retrieve -> Generate -> Inline Guardrail -> Retry/Fallback pipeline."""
    t0 = time.perf_counter()
    context = retrieve_context(query)

    for attempt in range(max_retries + 1):
        is_retry = attempt > 0
        candidate = generate_candidate(
            query=query,
            context=context,
            provider=provider,
            strict_retry=is_retry,
            simulate_hallucination=simulate_hallucination,
        )
        verdict_data = check_guardrail(context=context, response=candidate)

        if verdict_data["verdict"] == "PASS":
            return {
                "status": "APPROVED",
                "attempts": attempt + 1,
                "answer": candidate,
                "guardrail": verdict_data,
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    return {
        "status": "BLOCKED_FALLBACK",
        "attempts": max_retries + 1,
        "answer": "I cannot verify an accurate answer from the provided reference documents.",
        "last_blocked_candidate": candidate,
        "guardrail": verdict_data,
        "total_pipeline_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


if __name__ == "__main__":
    print("=== Case 1: Grounded RAG Response (Expected: APPROVED on Attempt 1) ===")
    r1 = guarded_rag_pipeline("When was the Eiffel Tower constructed?", provider="mock")
    print(r1, "\n")

    print("=== Case 2: Scripted Incorrect Answer -> Corrected Mock Retry (Expected: APPROVED on Attempt 2) ===")
    r2 = guarded_rag_pipeline(
        "When was the Eiffel Tower constructed?",
        provider="mock",
        simulate_hallucination=True,
    )
    print(r2)
