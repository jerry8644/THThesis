"""Read the 22 saved experiments in the current overview without modifying them."""
import json
from pathlib import Path

import run as helpers

OVERVIEW = helpers.ROOT / 'output/gelu-overview-parent-comparison-2026-10-06'
PRIOR = helpers.ROOT / 'output/gpt2-gelu-section-correction-gradient-2026-10-12'
LAYOUT = json.loads((OVERVIEW / 'grouped_layout.json').read_text())
PANELS = [p for group in LAYOUT['groups'] for p in group['panels']]
FIGURE = json.loads((OVERVIEW / 'overview_figure_manifest.json').read_text())
assert [p['id'] for p in PANELS] == [p['id'] for p in FIGURE['panels']]
assert len(PANELS) == 22
METRICS = {p['id']: p['metric'] for p in FIGURE['panels']}
DIRECTORIES = {}
for panel in PANELS:
    name = panel['id']
    if name == 'B0':
        DIRECTORIES[name] = None
        continue
    overrides = {
        'B1': 'gelu-h2-refined-center-2026-10-05',
        'N1': 'gelu-h2-refined-negative-step1-2026-10-05',
        'N2': 'gelu-h2-refined-negative-step2-2026-10-05',
        'S1': 'gelu-h2-symmetric-outer-half-2026-10-05',
        'S2': 'gelu-h2-symmetric-full-half-2026-10-05',
    }
    candidates = [OVERVIEW / 'experiments' / name,
                  helpers.ROOT / 'output' / overrides.get(name, panel['condition'])]
    if name in ['A1', 'A2']:
        candidates.insert(0, OVERVIEW / 'experiments' / {'A1': 'I5', 'A2': 'I6'}[name])
    directory = next((p for p in candidates if (p / 'refined.json').exists()), None)
    assert directory is not None, (name, candidates)
    result = json.loads((directory / 'refined.json').read_text())
    assert result['ppl'] == METRICS[name]['ppl'], name
    DIRECTORIES[name] = directory


def frozen_inputs():
    paths = [OVERVIEW / 'grouped_layout.json', OVERVIEW / 'overview_figure_manifest.json',
             helpers.ROOT / 'output/pdf/gelu_overview_parent_comparison_2026-10-06.pdf',
             helpers.ROOT / 'output/pdf/gelu_overview_signed_parent_comparison_2026-10-06.pdf']
    return {str(p): helpers.sha(p) for p in paths}
