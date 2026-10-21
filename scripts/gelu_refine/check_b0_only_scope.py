"""Reject forecast records that execute target or intermediate model states."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    manifest=json.loads((args.directory/'manifest.json').read_text())
    points=manifest.get('model_primal_alphas',manifest.get('alpha_points'))
    if points is None:
        points=[a for values in manifest.get('methods',{}).values() for a in values]
    print('Model execution states:',points,flush=True)
    assert points and all(a==0 for a in points), 'Uses a target or intermediate model, not B0-only.'
    audit=json.loads((args.directory/'model_execution_audit.json').read_text())
    assert audit['passed'] and all(c['alpha']==0 for c in audit['calls'])
    assert not audit['child_model_forward_used'] and not audit['intermediate_model_forward_used']
    predictions=json.loads((args.directory/'predictions.json').read_text())
    assert not predictions['child_actual_metric_used_for_prediction']
    print('B0-ONLY SCOPE CHECK PASSED',flush=True)


if __name__=='__main__':
    main()
