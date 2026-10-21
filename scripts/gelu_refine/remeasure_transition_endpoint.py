"""Fresh native endpoint inference after an integrated forecast is sealed."""
import argparse
import json
import math
import time
from pathlib import Path

from predict_gelu_transition_integrated import Runtime, direction_label, save, sha, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--forecast', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    forecast_path = args.forecast.resolve()
    forecast = json.loads(forecast_path.read_text())
    assert forecast['full_population']
    before, after = forecast['before'], forecast['after']
    out = args.output.resolve()
    assert not out.exists(), 'Use a new output directory.'
    out.mkdir(parents=True)
    started = time.monotonic()
    fingerprint = sha(forecast_path)
    rt = Runtime()
    rt.set_native(after)
    parent, baseline = forecast['parent_ppl'], forecast['baseline_erf_ppl']
    assert parent == rt.results[before]['ppl']
    assert baseline == rt.results['erf']['ppl']
    save(out/'manifest.json', dict(status='running', before=before, after=after,
        forecast_path=str(forecast_path), forecast_sha256=fingerprint,
        fresh_endpoint_inference=True, existing_endpoint_metrics_used_for_inference=False,
        model_and_dataset_verified=True, sources=rt.sources,
        input_pdf_sha256=rt.input_pdf_hashes, script_sha256=sha(Path(__file__))))
    rows = []
    with torch.inference_mode():
        for i, ids in enumerate(rt.ids):
            tokens = torch.tensor([ids])
            logits = rt.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                              use_cache=False).logits
            n = len(ids)-1
            nll = (float(torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                tokens[:, 1:].reshape(-1))) if n else None)
            rows.append(dict(sample=i, scored_tokens=n, nll=nll,
                             last_top1=int(logits[0, -1].argmax())))
            if i % 100 == 0 or i == len(rt.ids)-1:
                print(f'Fresh {after}: {i+1}/{len(rt.ids)}; {time.monotonic()-started:.1f}s', flush=True)
                save(out/'progress.json', dict(paragraphs_done=i+1,
                    paragraphs_total=len(rt.ids), elapsed_seconds=time.monotonic()-started))
    n = sum(r['scored_tokens'] for r in rows)
    assert n == forecast['scored_positions'] == 113711
    mean_nll = math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/n
    ppl = math.exp(mean_nll)
    matches = sum(r['last_top1']==int(rt.tops['erf'][i]) for i,r in enumerate(rows))
    actual_label = direction_label(ppl, parent, baseline)
    comparisons = {name: dict(predicted_label=v['predicted_direction_label'],
        actual_label=actual_label,
        classification_correct=v['predicted_direction_label']==actual_label,
        predicted_relative_ppl_pct=v['predicted_relative_ppl_pct'])
        for name,v in forecast['predictions'].items()}
    result = dict(condition=after, ppl=ppl, mean_nll=mean_nll,
        relative_ppl_vs_erf_pct=100*(ppl/baseline-1), scored_tokens=n,
        paragraphs=len(rows), matching_paragraphs=matches,
        last_token_top1_match_pct=100*matches/len(rows), samples=rows)
    save(out/'fresh_endpoint.json', result)
    # Historical scores are consulted only after fresh results are saved.
    historical = rt.results[after]
    max_nll = max(abs(r['nll']-s['nll']) for r,s in zip(rows,historical['samples'])
                  if r['scored_tokens'])
    same_tops = all(r['last_top1']==s['last_top1'] for r,s in zip(rows,historical['samples']))
    assert max_nll < 5e-5 and same_tops
    assert abs(ppl-historical['ppl']) < 1e-4
    validation = dict(passed=True, before=before, after=after,
        fresh_endpoint_ppl=ppl, fresh_relative_ppl_vs_erf_pct=result['relative_ppl_vs_erf_pct'],
        actual_direction_label=actual_label, forecast_comparisons=comparisons,
        forecast_sha256=fingerprint, forecast_unchanged=sha(forecast_path)==fingerprint,
        forecast_saved_before_fresh_endpoint=True,
        prospective_unknown_case=False,
        reason_not_blind='The historical endpoint result was already known; this is a fresh reproducibility check.',
        maximum_nll_difference_from_historical=max_nll, all_last_top1_identical=same_tops,
        ppl_difference_from_historical=ppl-historical['ppl'],
        runtime_seconds=time.monotonic()-started)
    save(out/'validation.json', validation)
    manifest=json.loads((out/'manifest.json').read_text())
    manifest.update(status='complete', runtime_seconds=time.monotonic()-started)
    save(out/'manifest.json', manifest)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
