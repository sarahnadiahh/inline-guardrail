import argparse
import base64
from pathlib import Path
import httpx

BASE_URL = "http://127.0.0.1:8000"


def discover_pdf_endpoint() -> str:
    """Inspects OpenAPI schema to find the demo PDF verification route."""
    resp = httpx.get(f"{BASE_URL}/openapi.json", timeout=10.0)
    resp.raise_for_status()
    paths = resp.json().get("paths", {})
    # This API accepts JSON containing filename/pdf_base64, not multipart uploads.
    path = '/v1/demo/pdf'
    methods = paths.get(path, {})
    if 'post' in methods:
        content = methods['post'].get('requestBody', {}).get('content', {})
        if 'application/json' not in content:
            raise RuntimeError('PDF route no longer accepts JSON; inspect its OpenAPI schema.')
        return path
    raise RuntimeError(f"Could not auto-detect PDF route from OpenAPI paths: {list(paths.keys())}")


def run_invalid_input_checks(pdf_endpoint: str, pdf_path: Path):
    print(f"=== Testing Invalid & Empty Inputs against {pdf_endpoint} ===")

    valid_pdf = base64.b64encode(pdf_path.read_bytes()).decode('ascii')
    cases = [
        ('Corrupt PDF', {'filename':'corrupt.pdf',
            'pdf_base64':base64.b64encode(b'This is plain text, not a PDF.').decode('ascii'),
            'answer':'A local test claim.'}, 400),
        ('Invalid base64', {'filename':'corrupt.pdf','pdf_base64':'!!!',
            'answer':'A local test claim.'}, 400),
        ('Empty PDF field', {'filename':'empty.pdf','pdf_base64':''}, 422),
        ('Empty query', {'filename':pdf_path.name,'pdf_base64':valid_pdf,'question':'   '}, 400),
        ('Missing query and answer', {'filename':pdf_path.name,'pdf_base64':valid_pdf}, 400),
    ]
    failures=[]
    for name, payload, expected in cases:
        response=httpx.post(f'{BASE_URL}{pdf_endpoint}',json=payload,timeout=30.0)
        ok=response.status_code==expected
        print(f'[{name}] HTTP {response.status_code}; expected {expected}; {"PASS" if ok else "FAIL"} -> {response.text[:160]}')
        if not ok: failures.append(name)
    if failures:
        raise RuntimeError('Input validation audit failed: '+', '.join(failures))
    print('All 5 input-validation checks passed. No Gemini generation requests were needed.')


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description='Audit the JSON PDF endpoint without Gemini generation.')
    root=Path(__file__).resolve().parent
    candidates=[root/'13. Heuristic Evaluation.pdf',root.parent/'13. Heuristic Evaluation.pdf']
    parser.add_argument('--pdf',type=Path,default=next((p for p in candidates if p.is_file()),candidates[0]))
    args=parser.parse_args()
    route = discover_pdf_endpoint()
    print(f"Discovered PDF route: {route}\n")
    run_invalid_input_checks(route,args.pdf)
