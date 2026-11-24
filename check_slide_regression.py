"""Diagnostic on a transcription of the reported slide, not the original PDF."""
import asyncio
import json
import os
from pathlib import Path

os.environ.setdefault('GUARDRAIL_MODEL', 'nli-fast')
import app
from pdf_evidence import normalize_slide_text

SOURCE = '''9. Prototyping
High-Fidelity (Hi-Fi) Prototyping
\uf06c It looks more like the final product and provide
more functionality
• e.g., software developed in Python, C, Etc.
• e.g., digital mock-ups with Figma
• e.g., functional hardware prototypes using
Arduino, 3D printing
\uf06c They allow for evaluation in real contexts (in situ)
and provide
valuable feedback on interaction constraints
15'''

CASES = [
    ('hi-fi prototyping is almost like the final product that allows evaluation in real contexts for valuable feedback.', 'PASS'),
    ('High-fidelity prototypes look like the final product.', 'PASS'),
    ('High-fidelity prototypes allow evaluation in real contexts and provide valuable feedback.', 'PASS'),
    ('High-fidelity prototypes do not allow evaluation in real contexts.', 'BLOCK'),
    ('High-fidelity prototypes provide no valuable feedback.', 'BLOCK'),
    ('High-fidelity prototypes do not look like the final product.', 'BLOCK'),
]


async def main():
    report = {'note': 'Screenshot transcription, not original PDF extraction.', 'model_mode': app.MODEL_MODE}
    async with app.lifespan(app.app):
        for name, context in [('raw', SOURCE), ('cleaned', normalize_slide_text(SOURCE))]:
            results = []
            for statement, expected in CASES:
                result = app.verify_claim(app.GuardrailRequest(context=context, response=statement)).model_dump()
                results.append({'statement': statement, 'expected': expected, **result})
            report[name] = results
            print(name, sum(r['verdict'] == r['expected'] for r in results), '/', len(results))
            for result in results:
                print(result['verdict'], result['pass_probability'], result['statement'])
    (Path(__file__).resolve().parent / 'slide_accuracy_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    asyncio.run(main())
