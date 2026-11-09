"""Independent saved-loss audit and comparison for the four folded evaluations."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def recompute(result, tokens):
    rows = result['samples']
    assert len(rows) == result['paragraphs'] == len(tokens)
    assert [r['sample'] for r in rows] == list(range(len(tokens)))
    assert [r['scored_tokens'] for r in rows] == [len(ids)-1 for ids in tokens]
    count = sum(r['scored_tokens'] for r in rows)
    assert count == result['scored_tokens']
    assert all(r['nll'] is None if r['scored_tokens'] == 0 else math.isfinite(r['nll']) for r in rows)
    loss = math.fsum(r['nll'] * r['scored_tokens'] for r in rows if r['scored_tokens']) / count
    ppl = math.exp(loss)
    assert ppl == result['ppl']
    if 'mean_nll' in result:
        assert loss == result['mean_nll']
    return loss, ppl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    folded = out / 'folded'
    assert not (folded/'comparison.json').exists()
    addendum = read(folded/'addendum.json')
    assert digest(folded/'addendum.json') == (folded/'addendum.sha256').read_text().strip()
    source = Path(__file__).parent/'folded_b_weight_linearization.py'
    assert digest(source) == addendum['source_sha256'] == digest(folded/source.name)
    assert digest(out/'freeze.json') == addendum['original_freeze_sha256']
    frozen = read(out/'freeze.json')
    for name, expected in frozen['files'].items():
        assert digest(out/name) == expected
    assert read(folded/'probe.json')['passed']
    rows = []
    input_hashes = {}
    for split in ['test', 'validation']:
        tokens = read(out/f'data/{split}_tokens.json')
        exact = read(out/split/'exact_erf/result.json')
        hermite = read(out/split/'all_hermite/result.json')
        exact_loss, exact_ppl = recompute(exact, tokens)
        hermite_loss, hermite_ppl = recompute(hermite, tokens)
        for caseid in ['lowB_768', 'lowB_1536']:
            result_path = folded/split/caseid/'result.json'
            original_path = out/split/caseid/'result.json'
            result, original = read(result_path), read(original_path)
            validation = read(result_path.parent/'validation.json')
            assert validation['passed'] and validation['result_sha256'] == digest(result_path)
            assert result['addendum_sha256'] == digest(folded/'addendum.json')
            new_loss, new_ppl = recompute(result, tokens)
            old_loss, old_ppl = recompute(original, tokens)
            total_tokens = sum(map(len, tokens))
            affine_channels = 768 if caseid == 'lowB_768' else 1536
            kept = 3072-affine_channels
            assert len(result['layer_audit']) == 12
            for layer, audit in enumerate(result['layer_audit']):
                assert audit['layer'] == layer
                assert audit['calls'] == len(tokens) and audit['tokens'] == total_tokens
                assert audit['retained_hermite_channels'] == kept
                assert audit['affine_channels'] == affine_channels
                assert audit['hermite_elements'] == total_tokens*kept
                assert -64 <= audit['audit_original_input_min'] <= audit['audit_original_input_max'] <= 64
                assert -64 <= audit['actual_hermite_input_min'] <= audit['actual_hermite_input_max'] <= 64
                assert audit['original_core_matrix_macs_per_token'] == 2*768*3072
                assert audit['folded_core_matrix_macs_per_token'] == 768*768+2*768*kept
                assert audit['additional_audit_matrix_macs_per_token'] == 768*3072
            new_match = sum(a['last_top1']==b['last_top1'] for a,b in zip(result['samples'],exact['samples']))
            old_match = sum(a['last_top1']==b['last_top1'] for a,b in zip(original['samples'],exact['samples']))
            assert new_match == result['matching_paragraphs'] and old_match == original['matching_paragraphs']
            assert result['relative_ppl_pct'] == 100*(new_ppl/exact_ppl-1)
            same_top = sum(a['last_top1']==b['last_top1'] for a,b in zip(result['samples'],original['samples']))
            deltas = [a['nll']-b['nll'] for a,b in zip(result['samples'],original['samples']) if a['scored_tokens']]
            reference_delta = 100*(hermite_ppl/exact_ppl-1)
            old_delta = 100*(old_ppl/exact_ppl-1)
            new_delta = 100*(new_ppl/exact_ppl-1)
            row = dict(split=split, case=caseid, affine_fraction=affine_channels/3072,
                       paragraphs=len(tokens), scored_tokens=result['scored_tokens'],
                       exact_erf_ppl=exact_ppl, all_hermite_ppl=hermite_ppl,
                       all_hermite_relative_ppl_pct=reference_delta,
                       unfused_ppl=old_ppl, folded_ppl=new_ppl,
                       unfused_relative_ppl_pct=old_delta, folded_relative_ppl_pct=new_delta,
                       folded_minus_unfused_ppl=new_ppl-old_ppl,
                       folded_vs_unfused_relative_ppl_pct=100*(new_ppl/old_ppl-1),
                       folded_minus_unfused_mean_nll=new_loss-old_loss,
                       maximum_paragraph_nll_difference=max(map(abs,deltas)),
                       folded_unfused_same_last_top1=same_top,
                       folded_unfused_different_last_top1=len(tokens)-same_top,
                       unfused_exact_last_top1_match=old_match,
                       folded_exact_last_top1_match=new_match,
                       unfused_farther_from_exact_ppl_than_all_hermite=abs(old_delta)>abs(reference_delta),
                       folded_farther_from_exact_ppl_than_all_hermite=abs(new_delta)>abs(reference_delta),
                       hermite_operation_reduction_fraction=affine_channels/3072,
                       original_core_matrix_macs_per_token_layer=2*768*3072,
                       folded_core_matrix_macs_per_token_layer=768*768+2*768*kept,
                       core_matrix_mac_reduction_fraction=1-(768*768+2*768*kept)/(2*768*3072),
                       audit_additional_matrix_macs_per_token_layer=768*3072,
                       result_sha256=digest(result_path), unfused_result_sha256=digest(original_path))
            rows.append(row)
            for path in [result_path, original_path, out/split/'exact_erf/result.json',out/split/'all_hermite/result.json']:
                input_hashes[str(path.relative_to(out))] = digest(path)
    conclusion_unchanged = all(r['unfused_farther_from_exact_ppl_than_all_hermite'] == r['folded_farther_from_exact_ppl_than_all_hermite'] for r in rows)
    result = dict(passed=True, rows=rows,
                  all_saved_losses_independently_recomputed=True,
                  all_token_counts_and_top1_independently_recomputed=True,
                  all_layer_calls_domain_and_operation_counts_checked=True,
                  conclusion_vs_all_hermite_unchanged=conclusion_unchanged,
                  no_predefined_acceptability_threshold=True,
                  no_inference_runtime_speedup_claim=True, no_proof_timing_claim=True,
                  rounding_note='float32 folded evaluation intentionally has a different operation order; no bitwise equivalence claim',
                  audit_note='full original x is additionally computed only for domain audit; excluded from core MAC counts and not used for output',
                  source_sha256=digest(Path(__file__)), addendum_sha256=digest(folded/'addendum.json'),
                  input_hashes=input_hashes)
    save(folded/'comparison.json', result)
    lines=['# B 權重選擇後的實際代數合併：完整推論', '',
           '固定25%與50%低B通道改用原已凍結的直線，其餘保留原Hermite。沒有重新擬合或調整選擇。', '',
           '|資料|直線比例|未合併 PPL|已合併 PPL|已合併相對 erf PPL|合併／未合併最後預測不同段數|',
           '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['split']}|{r['affine_fraction']:.0%}|{r['unfused_ppl']:.12f}|{r['folded_ppl']:.12f}|{r['folded_relative_ppl_pct']:+.9f}%|{r['folded_unfused_different_last_top1']}/{r['paragraphs']}|")
    lines += ['', '四份結果的全部儲存loss、計分數、最後位置top-1與12層運算次數均獨立重算通過。', '',
              '合併前後使用不同float32運算順序，所以不宣稱逐bit相同。double同輸入代數核對另見../diagnostics，不能將其誤差直接套用完整float32推論。', '',
              f"與全Hermite對照相比的PPL偏差判定是否改變：{'沒有改變' if conclusion_unchanged else '至少一組改變，請看comparison.json'}。未事先設定可接受品質門檻，不把節省運算自行判定為品質合格。", '',
              '25%／50%替代分別少做25%／50% Hermite；合併核心每位置每層矩陣MAC分別由4,718,592降為4,128,768／2,949,120，即減少12.5%／37.5%。', '',
              '這次另做完整原x的範圍audit，每位置每層增加2,359,296個矩陣MAC；audit不產生實際模型輸出，也不計入上述核心表。上述數字沒有包含離線合併、偏差加法、非線性與proof/range成本，不代表實際推論或proof加速。', '',
              '各次完整stdout/stderr保存在logs；跑前固定設定在addendum.json，來源、原始逐段結果及comparison.json均保留。', '']
    (folded/'RESULTS.md').write_text('\n'.join(lines))
    shutil_source=folded/Path(__file__).name
    assert not shutil_source.exists()
    shutil_source.write_bytes(Path(__file__).read_bytes())
    save(folded/'report_artifact_hashes.json', {str(path.relative_to(folded)):digest(path) for path in sorted(folded.rglob('*')) if path.is_file() and path.name!='report_artifact_hashes.json'})
    print(json.dumps(dict(passed=True, conclusion_unchanged=conclusion_unchanged, rows=rows),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
