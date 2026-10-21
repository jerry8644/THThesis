"""Assert the actual user criterion, using either saved or improved forecasts."""
import argparse
import json
import math
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def label(ppl, parent, baseline):
    change = abs(ppl-baseline)-abs(parent-baseline)
    return 'better' if change < 0 else 'worse' if change > 0 else 'same'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation', type=Path)
    p.add_argument('--method', default='original')
    p.add_argument('--before', default='B1')
    p.add_argument('--after', default='H1')
    args = p.parse_args()
    if args.validation:
        data = json.loads(args.validation.read_text())
        if 'methods' in data:
            row = data['methods'][args.method]
            parent, baseline = data['parent_ppl'], data['baseline_erf_ppl']
            prediction, actual = row['predicted_child_ppl'], data['actual_child_ppl']
        else:
            manifest = json.loads(args.validation.with_name('manifest.json').read_text())
            forecast_path = Path(manifest['forecast_path'])
            assert hashlib.sha256(forecast_path.read_bytes()).hexdigest()==data['forecast_sha256']
            forecast = json.loads(forecast_path.read_text())
            row = forecast['predictions'][args.method]
            parent, baseline = forecast['parent_ppl'], forecast['baseline_erf_ppl']
            prediction, actual = row['predicted_child_ppl'], data['fresh_endpoint_ppl']
        assert math.isclose(prediction, parent*math.exp(row['delta_mean_nll']),
                            rel_tol=0, abs_tol=1e-10)
    else:
        source = ROOT/'output/gelu-section-error-diagnosis-2026-10-06'
        edge = json.loads((source/'all_groups_nll_sensitivity_summary.json').read_text())[
            'edges'][f'{args.before}->{args.after}']
        exact = json.loads((source/'all_groups_exact_nll_summary.json').read_text())[
            'edges'][f'{args.before}->{args.after}']
        parent, baseline = exact['parent_ppl'], exact['erf_ppl']
        prediction, actual = edge['linearized_child_ppl'], edge['actual_child_ppl']
    predicted_label, actual_label = label(prediction, parent, baseline), label(actual, parent, baseline)
    print(f'{args.before}->{args.after} {args.method}: predicted={predicted_label}; measured={actual_label}')
    assert predicted_label == actual_label, 'Absolute relative PPL direction mismatch'
    print('DIRECTION AUDIT PASSED')


if __name__ == '__main__':
    main()
