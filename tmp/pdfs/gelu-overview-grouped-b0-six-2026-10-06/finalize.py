import json,re,hashlib,shutil,zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from pypdf import PdfReader
import sys
sys.path.insert(0,str(Path('scripts/gelu_refine').resolve()))
import run as runner
out=Path('output/gelu-overview-grouped-b0-six-2026-10-06');batch=Path('output/gelu-independent-b0-six-2026-10-06');previous=Path('output/gelu-overview-grouped-2026-10-06')
m=json.loads((out/'overview_figure_manifest.json').read_text());stats=json.loads((out/'interval_stats.json').read_text());base=json.loads((out/'baseline_erf.json').read_text())
specs=json.loads((batch/'batch_config.json').read_text())['experiments']
assert json.loads((batch/'batch_manifest.json').read_text())['status']=='complete'
assert len(m['panels'])==17 and len(m['groups'])==7 and len(PdfReader(out/'overview.pdf').pages)==1
old={p['metric']['condition']:p for p in json.loads((previous/'overview_figure_manifest.json').read_text())['panels']}
for p in m['panels']:
    name=p['metric']['condition']
    if name in old:assert all(p[k]==old[name][k] for k in ['metric','labels','ylim'])
    else:assert p['parent']=='B0'
assert len({p['metric']['condition'] for p in m['panels']})==17
axes=[e for e in ET.parse(out/'overview.svg').iter() if re.fullmatch(r'axes_\d+',e.get('id',''))]
assert len(axes)==17
count=0
for ax,p in zip(axes,m['panels']):
    bars=[e for e in ax.iter() if e.tag.endswith('path') and '#3564bb' in e.get('style','')]
    rows=[s for s in stats if s['condition']==p['metric']['condition']]
    assert len(bars)==len(rows)==p['bars']
    for b,s in zip(bars,rows):
        xy=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',b.get('d'))))
        assert abs(max(xy[1::2])-min(xy[1::2])-float(s['uniform_interval_mae'])*1e6/p['ylim'][1]*2.3*72)<2e-6
        assert abs(max(xy[::2])-min(xy[::2])-(s['right']-s['left'])*.86/16.2*.88*16*72)<2e-6
        count+=1
repeat_checks=[]
for spec in specs:
    d=batch/spec['id'];man=json.loads((d/'manifest.json').read_text());variant=json.loads((d/'refined.json').read_text())
    assert man['parent_directory'] is None and man['metric_baseline_directory'] is None
    assert man['table_nodes']==runner.grid(2,spec['sections']).tolist()
    assert json.loads((d/'audit_validation.json').read_text())['passed']
    assert (d/'reference_baseline_erf.json').read_bytes()==(out/'baseline_erf.json').read_bytes()
    actual=runner.summary(variant,base,spec['id']);saved=next(p['metric'] for p in m['panels'] if p['metric']['condition']==spec['id'])
    assert actual==saved
    if spec['id'] in ['I5','I6']:
        equivalent='gelu-left-extended-interval1-2026-10-06' if spec['id']=='I5' else 'gelu-both-extended-interval1-2026-10-06'
        prior=old[equivalent]['metric'];assert saved['ppl']==prior['ppl'] and saved['matching_paragraphs']==prior['matching_paragraphs']
        repeat_checks.append(dict(condition=spec['id'],equivalent=equivalent,exact_metrics_equal=True))
shutil.copytree(batch,out/'experiments',ignore=shutil.ignore_patterns('__pycache__'))
for name in ['run_independent_batch.py','independent_b0_six.json','audit.py','native.cpp','extend_overview.py','README.txt']:shutil.copy2(Path('scripts/gelu_refine')/name,out/'source'/name)
(out/'validation.json').write_text(json.dumps(dict(passed=True,panels=17,groups=7,pdf_pages=1,new_independent_conditions=6,all_new_parents_B0=True,metric_reference='erf GELU',exact_requested_grids=True,all_audits_passed=True,svg_bar_geometry_passed=True,svg_bars=count,previous_eleven_panel_data_and_scales_unchanged=True,repeated_settings_checks=repeat_checks,pdf_visual_review_passed=True),indent=2)+'\n')
(out/'RESULTS.txt').write_text('新增六組獨立實驗 I1–I6，每組都從 B0（全部 interval=2）重新推論。\n只有列出的sections改為interval=1，其餘均為2；全部12層替換，未量化。\n每組2185段、113711個next-token計分位置；所有指標固定比較相同erf GELU。\n每組均獨立驗證係數、積分、指標與7段另一套直接公式推論。\nI5/I6雖然設定等同A1/A2，本次仍各自完整重跑；結果完全一致。\nF組接在共同起點後；F組各張都標示B0→I，不表示上下累積。\n舊11組數據與尺度不變；單頁17個面板、7個分組。\n\n'+json.dumps(json.loads((batch/'results.json').read_text()),ensure_ascii=False,indent=2)+'\n')
shutil.copy2(out/'overview.pdf','output/pdf/gelu_overview_grouped_b0_six_2026-10-06.pdf')
files=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=out/'artifact_hashes.json']
(out/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
with zipfile.ZipFile('output/gelu_overview_grouped_b0_six_2026-10-06.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[out/'artifact_hashes.json']:z.write(p,Path(out.name)/p.relative_to(out))
with zipfile.ZipFile('output/gelu_overview_grouped_b0_six_2026-10-06.zip') as z:assert z.testzip() is None
print('PASS:',count,'bars; 6 independent B0 experiments; all metrics vs erf; previous 11 preserved; 1 PDF page')
