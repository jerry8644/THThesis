"""Check a saved prediction against measured PPL using a fixed error target."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('result', type=Path)
    p.add_argument('--method', default='gauss2')
    p.add_argument('--max-error-pp', type=float, default=.05)
    args = p.parse_args()
    data = json.loads(args.result.read_text())
    if 'comparison' in data:
        c = data['comparison']
        predicted, actual, baseline = c['predicted_b1_ppl'], c['actual_b1_ppl'], c['baseline_erf_ppl']
    else:
        assert data['full_population'], 'A calibration subset is not full-population validation.'
        forecast_path = args.result.with_name('predictions.json')
        forecast = json.loads(forecast_path.read_text())
        assert hashlib.sha256(forecast_path.read_bytes()).hexdigest() == data['forecast_sha256']
        assert not forecast['child_endpoint_forward_used']
        assert not forecast['child_measured_ppl_used_for_prediction']
        assert forecast['scored_positions'] == 113711
        predicted = forecast['predictions'][args.method]['predicted_child_ppl']
        actual, baseline = data['actual_child_ppl'], data['baseline_erf_ppl']
    error = abs(100*(predicted/baseline-1)-100*(actual/baseline-1))
    print(f'{args.method}: relative-PPL error={error:.9f} percentage points; '
          f'predeclared target<={args.max_error_pp:.6f}', flush=True)
    assert error <= args.max_error_pp, 'Prediction exceeds the predeclared diagnostic tolerance.'
    print('ACCURACY CHECK PASSED', flush=True)


if __name__ == '__main__':
    main()
