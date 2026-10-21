"""Independently reconcile exported section CSVs with saved integer arrays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    out = args.source.resolve()
    summary = json.loads((out/'summary.json').read_text())
    assert summary['status'] == 'complete'
    per_layer, total = summary['values_per_layer'], summary['values_per_version']
    assert per_layer == summary['tokens'] * summary['channels_per_layer']
    assert total == per_layer * summary['layers']
    versions = summary['versions']
    reference_first_layer = None
    checks = {}
    for name, version in versions.items():
        with np.load(out/f'{name}_counts.npz') as data:
            nodes, counts, common_nodes, common = [data[k].copy() for k in
                                                   ['nodes','counts','common_nodes','common_counts']]
        assert np.array_equal(counts, version['counts'])
        assert np.array_equal(nodes, version['nodes'])
        assert np.array_equal(common, version['common_counts'])
        assert np.all(np.diff(nodes) > 0) and nodes[0] == -64 and nodes[-1] == 64
        assert np.all(counts >= 0) and np.all(counts.sum(axis=1) == per_layer)
        assert np.array_equal(counts.sum(axis=0), version['all_layers_counts'])
        for j, (a,b) in enumerate(zip(nodes,nodes[1:])):
            assert np.array_equal(counts[:,j], common[:,(common_nodes[:-1]>=a)&(common_nodes[1:]<=b)].sum(axis=1))
        if reference_first_layer is None:
            reference_first_layer = common[0]
        else:
            # The first GELU input precedes the first changed activation.
            assert np.array_equal(common[0], reference_first_layer)
        for suffix, expected in [('per_layer',12*(len(nodes)-1)),('all_layers',len(nodes)-1)]:
            with (out/f'{name}_{suffix}.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            assert len(rows) == expected
            keys=set()
            for row in rows:
                j=int(row['section'])-1
                layer=int(row.get('layer',0))-1
                key=(layer,j)
                assert key not in keys
                keys.add(key)
                assert float(row['left']) == nodes[j] and float(row['right']) == nodes[j+1]
                assert row['right_inclusive'] == str(j==len(nodes)-2)
                count=int(counts[layer,j]) if suffix=='per_layer' else int(counts[:,j].sum())
                assert int(row['count']) == count
                denominator=per_layer if suffix=='per_layer' else total
                assert abs(float(row['percentage']) - 100*count/denominator) < 1e-12
        checks[name]=dict(native_sections=len(nodes)-1, exact_integer_totals=True,
                          csv_rows_and_percentages_verified=True,
                          common_to_native_reconstruction_verified=True,
                          first_layer_common_counts_match_all_versions=True)
    for filename, expected in [('all_versions_per_layer.csv',sum(12*(len(v['nodes'])-1) for v in versions.values())),
                               ('all_versions_all_layers.csv',sum(len(v['nodes'])-1 for v in versions.values())),
                               ('common_sections_per_layer.csv',3*12*(len(summary['common_nodes'])-1))]:
        with (out/filename).open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==expected
        assert set(r['version'] for r in rows)==set(versions)
        if filename.startswith('all_versions_'):
            suffix=filename.removeprefix('all_versions_')
            expected_rows=[]
            for name in versions:
                with (out/f'{name}_{suffix}').open(encoding='utf-8-sig') as f:
                    expected_rows.extend(csv.DictReader(f))
            assert rows == expected_rows
        else:
            edges=summary['common_nodes']
            for row in rows:
                j=edges.index(float(row['left']))
                assert float(row['right']) == edges[j+1]
                count=versions[row['version']]['common_counts'][int(row['layer'])-1][j]
                assert int(row['count']) == count
                assert abs(float(row['percentage'])-100*count/per_layer) < 1e-12
    paths=list(out.glob('*.csv'))+list(out.glob('*.npz'))+[out/'summary.json']
    receipt=dict(passed=True,versions=checks,
                 artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'audit_validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,versions=checks),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
