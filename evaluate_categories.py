"""Summarize an existing comparison report without running models or tuning thresholds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_verifiers import metrics


def summarize(report, model, threshold):
    grouped = defaultdict(list)
    for row in report['results']:
        category = row.get('category') or row.get('role_family') or row.get('filename') or 'uncategorized'
        grouped[category].append(row)
    result = {}
    for category, rows in grouped.items():
        probabilities = [r['models'][model]['pass_probability'] for r in rows]
        result[category] = {'examples': len(rows), **metrics(rows, probabilities, threshold)}
    rows = report['results']
    return {'model': model, 'threshold': threshold, 'overall': metrics(
        rows, [r['models'][model]['pass_probability'] for r in rows], threshold),
        'categories': result,
        'note': 'Descriptive scores only; no threshold selection. Small categories are uncertain. '
                'Previously inspected diagnostic data is not an independent final test.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--model', default='fine-tuned-fp32')
    parser.add_argument('--threshold', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    result = summarize(report, args.model, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    for category, score in result['categories'].items():
        print(f'{category}: n={score["examples"]}, F1={score["macro_f1"]:.4f}, '
              f'false PASS={score["false_pass"]}, false BLOCK={score["false_block"]}')


if __name__ == '__main__':
    main()
