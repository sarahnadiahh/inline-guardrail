import asyncio
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import statistics
import time
import httpx

URL = "http://127.0.0.1:8000/predict"

PAYLOADS = [
    {
        "context": (
            "Established in the 1910s to enforce Japanese colonial rule in Korea, the Government-General of Korea "
            "replaced the Residency-General that had been set up after the 1905 Eulsa Treaty. It held absolute power "
            "granted by the Japanese emperor, could issue independent laws called Governor-General Ordinances, operated "
            "within Japanese law with full control in Korea, and commanded Japanese military forces stationed in Korea. "
            "Under Military Rule, military police (gendarmerie) were deployed in schools and streets to maintain control, "
            "and freedoms of speech, press, and assembly were removed to prevent organized resistance. Military police "
            "commanders were appointed as provincial police chiefs, giving the military direct control over civil affairs, "
            "while secret police investigated and arrested Korean resisters, especially targeting righteous armies. "
            "Symbolically, the Government-General building was constructed inside Gyeongbokgung Palace, the largest royal "
            "palace, and Japan referred to Korea as Joseon instead of the Korean Empire (Daehan Jeguk). In 1909, "
            "Changgyeonggung Palace was renamed Changgyeongwon and opened to the public as a park with a zoo to signify "
            "the collapse of the monarchy."
        ),
        "response": (
            "Under Japanese military rule in the 1910s, military police commanders served as provincial police chiefs "
            "while secret police targeted righteous armies and suppressed freedoms of speech, press, and assembly."
        ),
    },
    {
        "context": (
            "Wolfgang Amadeus Mozart was born in Salzburg, an independent Austrian city ruled by a despotic archbishop, "
            "where his father Leopold served as a violinist and composer. When Wolfgang and his older sister Nannerl "
            "showed remarkable musical talent at an early age, Leopold trained them and toured them throughout Europe as "
            "child prodigies. By age three Mozart's perfect pitch was recognized, at five he was an accomplished "
            "harpsichord player, at six he was composing, and before his twenties he had written thirty-four symphonies, "
            "sixteen quartets, and five operas. At sixteen he was appointed third concertmaster of Salzburg, responsible "
            "for church music, though his interests lay in opera and instrumental works. In 1781, over his father's "
            "objections, he left the archbishopric and settled in Vienna as a freelance musician, achieving major success "
            "with the Singspiel Die Entführung aus dem Serail and marrying Constanze Weber in 1782. In 1787, a few months "
            "after his father's death, Mozart received a salaried appointment as imperial-court chamber music composer to "
            "Joseph II, second only to court Kapellmeister Antonio Salieri. Despite economic strain during the Austro-Turkish "
            "War of 1788–1790, his productivity remained high until his unexpected death from a sudden high fever at age thirty-five."
        ),
        "response": (
            "Mozart left Salzburg for Vienna in 1781 with his father Leopold's full blessing and was later appointed "
            "court Kapellmeister ahead of Antonio Salieri."
        ),
    },
    {
        "context": (
            "Heuristic evaluation is an inspection method without users in which researchers or usability experts judge "
            "whether user-interface elements conform to established usability principles known as heuristics. Typically, "
            "three to five evaluators can identify about 75 percent of usability problems. Nielsen's ten heuristics include "
            "visibility of system status, match between system and the real world through conventions like skeuomorphism, "
            "user control and freedom with clearly marked exits such as undo and redo, consistency and standards across "
            "platform conventions, and error prevention that eliminates error-prone conditions before problems occur. "
            "Additional heuristics emphasize recognition rather than recall by keeping objects and options visible, "
            "flexibility and efficiency of use through accelerators like keyboard shortcuts for expert users, aesthetic and "
            "minimalist design that removes irrelevant clutter, helping users recognize, diagnose, and recover from errors "
            "using plain language rather than raw codes like 404, and providing searchable help and documentation."
        ),
        "response": (
            "According to Nielsen's heuristics, systems should prevent errors before they happen, support undo and redo "
            "for user control, and express error messages in plain language instead of raw numeric codes."
        ),
    },
    {
        "context": (
            "Triggered by the March 1st Movement in 1919, the first mass nationwide protest against Japanese colonial rule, "
            "Japan recognized the limits of oppressive military rule and shifted toward Cultural Rule in the 1920s to gain "
            "Korean compliance through limited cultural autonomy. During the 1920s, Japan also introduced the Rice Production "
            "Increase Plan to address declining output and the 1918 rice riots in Japan, requiring Korean farmers to fund "
            "irrigation and land reclamation while exporting most rice to Japan. In the 1930s, following the 1931 Manchurian "
            "Incident and the creation of the puppet state Manchukuo under figurehead ruler Puyi, Japan moved toward aggressive "
            "continental expansion, the Second Sino-Japanese War in 1937, and the Pacific War in 1941. Under total war "
            "mobilization from 1937 to 1945, colonial policy shifted from cultural acceptance to cultural annihilation through "
            "assimilation: Korean language education was ended, Japanese became mandatory, Koreans were forced to adopt "
            "Japanese-style names, and students and workers recited the Imperial Subjects' Oath and bowed to Shinto shrines."
        ),
        "response": (
            "After the 1919 March 1st Movement, Japan replaced military rule with cultural rule, and later during total war "
            "mobilization from 1937 to 1945 forced Koreans to adopt Japanese names and recite the Imperial Subjects' Oath."
        ),
    },
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def run_load_test(concurrency: int, total_requests: int = 80) -> dict:
    sem = asyncio.Semaphore(concurrency)
    e2e_latencies: list[float] = []
    srv_latencies: list[float] = []
    token_counts: list[int] = []
    success = 0
    errors = 0
    observations = []

    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        # Warmup request
        warmup = await client.post(URL, json=PAYLOADS[0])
        warmup.raise_for_status()

        async def worker(idx: int):
            nonlocal success, errors
            payload = PAYLOADS[idx % len(PAYLOADS)]
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(URL, json=payload)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        data = resp.json()
                        tokens = int(data['token_count'])
                        server_ms = float(data['latency_ms'])
                        success += 1
                        e2e_latencies.append(elapsed_ms)
                        srv_latencies.append(server_ms)
                        token_counts.append(tokens)
                        observations.append({'request_index':idx,'payload_index':idx % len(PAYLOADS),
                            'status':200,'token_count':tokens,'server_ms':server_ms,'e2e_ms':elapsed_ms})
                    else:
                        errors += 1
                        observations.append({'request_index':idx,'status':resp.status_code})
                except Exception as error:
                    errors += 1
                    observations.append({'request_index':idx,'error_type':type(error).__name__})

        wall_start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(total_requests)))
        wall_elapsed = time.perf_counter() - wall_start

    return {
        "conc": concurrency,
        "success": success,
        "errors": errors,
        "avg_tokens": statistics.mean(token_counts) if token_counts else 0.0,
        "min_tokens": min(token_counts) if token_counts else None,
        "max_tokens": max(token_counts) if token_counts else None,
        "rps": success / wall_elapsed if wall_elapsed > 0 else 0.0,
        "srv_p50": percentile(srv_latencies, 50),
        "e2e_p50": percentile(e2e_latencies, 50),
        "e2e_p95": percentile(e2e_latencies, 95),
        "e2e_p99": percentile(e2e_latencies, 99),
        "observations": observations,
    }


async def main():
    parser=argparse.ArgumentParser(description='Warm Docker HTTP benchmark; never calls Gemini.')
    parser.add_argument('--requests',type=int,default=80)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.requests < 1: parser.error('--requests must be positive')
    if args.output and args.output.exists(): parser.error('Preserve existing results; use a new output file.')
    async with httpx.AsyncClient(timeout=15) as client:
        health=await client.get(URL.rsplit('/',1)[0]+'/health');health.raise_for_status()
    results=[]
    header = (
        f"{'Conc':>4} | {'Success':>7} | {'Errors':>6} | {'Tokens':>6} | "
        f"{'RPS':>6} | {'Srv p50':>8} | {'E2E p50':>8} | {'E2E p95':>8} | {'E2E p99':>8}"
    )
    print(header)
    print("-" * len(header))
    for conc in (1, 4, 8):
        res = await run_load_test(concurrency=conc, total_requests=args.requests)
        results.append(res)
        print(
            f"{res['conc']:>4} | {res['success']:>7} | {res['errors']:>6} | {res['avg_tokens']:>6.1f} | "
            f"{res['rps']:>6.2f} | {res['srv_p50']:>7.2f}ms | {res['e2e_p50']:>7.2f}ms | "
            f"{res['e2e_p95']:>7.2f}ms | {res['e2e_p99']:>7.2f}ms"
        )
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({'utc_time':datetime.now(timezone.utc).isoformat(),
            'url':URL,'api_health':health.json(),'requests_per_level':args.requests,
            'note':'One run per concurrency; warmups excluded. Server time includes tokenization and postprocessing. End-to-end time excludes waiting for the client semaphore. P99 from 80 requests is a noisy tail estimate; this is not a sustained production capacity test.',
            'payloads':PAYLOADS,'results':results},indent=2),encoding='utf-8')
        print('Saved:',args.output)


if __name__ == "__main__":
    asyncio.run(main())
