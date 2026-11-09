"""Measure full GPT-2 inference after a fixed additive error at every GELU output."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import torch
from transformers import GPT2LMHeadModel
import run as runner


def read(path):
    return json.loads(path.read_text())


class OffsetGELU(torch.nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta
        self.calls = self.elements = 0
        self.low, self.high = math.inf, -math.inf

    def forward(self, x):
        assert x.dtype == torch.float32 and x.device.type == 'cpu'
        exact = torch.nn.functional.gelu(x, approximate='none')
        # Add the requested decimal offset in float64, then round once to float32.
        y = (exact.double() + self.delta).float()
        self.calls += 1
        self.elements += x.numel()
        self.low = min(self.low, float(x.min()))
        self.high = max(self.high, float(x.max()))
        return y


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    ref = runner.DEFAULT_REFERENCE
    hashes = read(ref/'artifact_hashes.json')
    names = ['token_ids.json', 'baseline_erf.json', 'manifest.json', 'run_model.py']
    for name in names:
        assert runner.sha(ref/name) == hashes[name]
        shutil.copy2(ref/name, out/('reference_'+name))
    shutil.copy2(Path(__file__), out/Path(__file__).name)
    shutil.copy2(runner.HERE/'run.py', out/'runner_source.py')
    cases = [dict(id=f'FE{power}{sign}', delta=direction*10.0**(-power), power=power)
             for power in [1, 2, 3] for sign, direction in [('P', 1), ('N', -1)]]
    plan = dict(cases=cases, formula='float32(float64(torch GELU approximate=none(x)) + delta)',
                reference=str(ref), reference_hashes={n: runner.sha(ref/n) for n in names},
                scope='Every scalar GELU output, all x, all 12 layers, all input positions',
                model='GPT-2', dataset='WikiText-2 raw test', paragraphs=2185,
                scored_tokens=113711, max_tokens=64, batch_size=1, threads=4,
                dtype='float32 model; float64 offset addition; float32 activation output',
                quantization=False, attention='eager',
                top1='Each paragraph last-position argmax vs exact erf GELU',
                relative_ppl='100*(candidate_ppl/baseline_ppl-1)',
                interpretation='Fixed absolute output offset; neither relative error nor random noise',
                source_sha256=runner.sha(Path(__file__)), runner_sha256=runner.sha(runner.HERE/'run.py'))
    runner.save(out/'plan.json', plan)
    (out/'plan.sha256').write_text(runner.sha(out/'plan.json')+'\n')
    for name in ['baseline_control']+[c['id'] for c in cases]:
        (out/name).mkdir()


def initialize(output):
    global OUT, PLAN, MODEL, ENCODED, BASELINE, SOURCE
    OUT = Path(output)
    PLAN = read(OUT/'plan.json')
    assert runner.sha(OUT/'plan.json') == (OUT/'plan.sha256').read_text().strip()
    assert runner.sha(Path(__file__)) == PLAN['source_sha256']
    assert runner.sha(runner.HERE/'run.py') == PLAN['runner_sha256']
    ref = Path(PLAN['reference'])
    for name, digest in PLAN['reference_hashes'].items():
        assert runner.sha(ref/name) == digest
    manifest = read(ref/'manifest.json')
    assert torch.__version__ == manifest['torch']
    assert __import__('transformers').__version__ == manifest['transformers']
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    MODEL = GPT2LMHeadModel.from_pretrained(runner.verified_model_path(manifest),
                local_files_only=True, attn_implementation='eager').eval()
    MODEL.requires_grad_(False)
    ids = read(ref/'token_ids.json')
    assert len(ids) == 2185 and sum(len(x)-1 for x in ids) == 113711
    ENCODED = [dict(input_ids=torch.tensor([x]), attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    BASELINE = read(ref/'baseline_erf.json')
    SOURCE = runner.load_module(ref/'run_model.py', 'fixed_error_reference')


def evaluate(case):
    exp = OUT/case['id']
    SOURCE.HERE = exp
    if case['id'] == 'baseline_control':
        result, _ = SOURCE.evaluate(MODEL, ENCODED, None, None, None, None)
        assert result['samples'] == BASELINE['samples'] and result['ppl'] == BASELINE['ppl']
        runner.save(exp/'validation.json', dict(passed=True, all_2185_samples_bitwise_reproduced=True))
        return dict(id=case['id'], ppl=result['ppl'])
    delta = case['delta']
    points = torch.tensor([-100., -64., -4., -2., -1., 0., 1., 2., 64., 100.])
    exact = torch.nn.functional.gelu(points, approximate='none').numpy()
    actual = OffsetGELU(delta)(points).numpy()
    expected = np.asarray([np.float32(float(v)+delta) for v in exact])
    assert np.array_equal(actual, expected)
    runner.save(exp/'kernel_validation.json', dict(passed=True, tested_points=points.tolist(),
                delta=delta, actual_output=actual.tolist(), independently_added_output=expected.tolist()))
    SOURCE.Hermite = lambda h, lib: OffsetGELU(delta)
    result, _ = SOURCE.evaluate(MODEL, ENCODED, 1, (), None, [r['last_top1'] for r in BASELINE['samples']])
    (exp/'h1.json').rename(exp/'refined.json')
    nll = math.fsum(r['nll']*r['scored_tokens'] for r in result['samples'] if r['scored_tokens'])/113711
    assert math.exp(nll) == result['ppl']
    assert result['paragraphs'] == 2185 and result['scored_tokens'] == 113711
    assert [r['sample'] for r in result['samples']] == list(range(2185))
    assert len(result['layer_audit']) == 12
    row = dict(**case, **runner.summary(result, BASELINE, case['id']), seconds=result['seconds'])
    runner.save(exp/'result.json', row)
    runner.save(exp/'audit_validation.json', dict(passed=True, full_loss_recomputed=True,
                all_layers_and_elements_counted=True, offset_applies_outside_minus4_plus2=True))
    print('DONE '+json.dumps(row), flush=True)
    return row


def report(out):
    plan = read(out/'plan.json')
    assert read(out/'baseline_control/validation.json')['passed']
    baseline = read(out/'baseline_control/baseline_erf.json')
    rows = []
    for c in plan['cases']:
        exp = out/c['id']
        assert read(exp/'audit_validation.json')['passed']
        r = read(exp/'refined.json')
        assert r['ppl'] == math.exp(math.fsum(s['nll']*s['scored_tokens'] for s in r['samples'] if s['scored_tokens'])/113711)
        rows.append(read(exp/'result.json'))
    runner.save(out/'results.json', rows)
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines = ['每次 GELU 輸出固定加入誤差：GPT-2 完整實測', '',
             '全部12層、全部輸入值；2,185段、113,711個計分位置。',
             f'精確 erf GELU PPL = {baseline["ppl"]:.14f}，完整重新推論逐段重現。',
             'top-1 match 比較每段最後位置；相對PPL = 100×(本組PPL/精確PPL−1)。', '',
             '| GELU 輸出偏移 | top-1 match | PPL | 相對 PPL |', '|---|---:|---:|---:|']
    for r in rows:
        sign = '+' if r['delta'] > 0 else '−'
        exponent = {1:'¹',2:'²',3:'³'}[r['power']]
        lines.append(f'| {sign}10⁻{exponent} | {r["matching_paragraphs"]}/2185（{r["last_token_top1_match_pct"]:.4f}%） | {r["ppl"]:.8f} | {r["delta_ppl_pct"]:+.8f}% |')
    lines += ['', '這是固定同方向的絕對偏移，不代表隨機誤差、相對誤差或所有同誤差上限的近似方法。',
              '實作從精確 GELU 的 float32 輸出，以 float64 加指定偏移後轉回 float32，因此實際差值含最後捨入。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    runner.save(out/'completion.json', dict(passed=True, cases=6, baseline_fully_reproduced=True))
    print('\n'.join(lines), flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();out=args.output.resolve()
    if not out.exists():prepare(out)
    plan=read(out/'plan.json')
    tasks=[dict(id='baseline_control')]+plan['cases']
    tasks=[c for c in tasks if not (out/c['id']/('validation.json' if c['id']=='baseline_control' else 'audit_validation.json')).exists()]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(out),)) as pool:
        fs=[pool.submit(evaluate,c) for c in tasks]
        for f in as_completed(fs):print('VERIFIED '+f.result()['id'],flush=True)
    report(out)


if __name__ == '__main__':main()
