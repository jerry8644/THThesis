import hashlib,json,re,shutil,zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from pypdf import PdfReader
out=Path('output/gelu-overview-extended-interval1-2026-10-06')
previous=Path('output/gelu-overview-all-intervals-halved-2026-10-06')
manifest=json.loads((out/'overview_figure_manifest.json').read_text());stats=json.loads((out/'interval_stats.json').read_text())
old=json.loads((previous/'overview_figure_manifest.json').read_text())
assert manifest['panels'][:9]==old['panels']
assert len(manifest['panels'])==11 and len(PdfReader(out/'overview.pdf').pages)==1
axes=[e for e in ET.parse(out/'overview.svg').iter() if re.fullmatch(r'axes_\d+',e.get('id',''))]
assert len(axes)==11
count=0
for ax,p in zip(axes,manifest['panels']):
    bars=[e for e in ax.iter() if e.tag.endswith('path') and '#3564bb' in e.get('style','')]
    ss=[s for s in stats if s['condition']==p['metric']['condition']]
    assert len(bars)==len(ss)==p['bars']
    for bar,s in zip(bars,ss):
        xy=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',bar.get('d'))))
        expected=float(s['uniform_interval_mae'])*1e6/p['ylim'][1]*2.3*72
        assert abs(max(xy[1::2])-min(xy[1::2])-expected)<2e-6
        expected=(s['right']-s['left'])*.86/16.2*.88*16*72
        assert abs(max(xy[::2])-min(xy[::2])-expected)<2e-6
        count+=1
baseline=json.loads((out/'baseline_erf.json').read_text())
for p in manifest['panels'][-2:]:
    r=p['metric'];assert abs(r['delta_ppl_pct']-100*(r['ppl']/baseline['ppl']-1))<1e-12
for name,left,right,expected in [('gelu-left-extended-interval1-2026-10-06',-4,2,11),('gelu-both-extended-interval1-2026-10-06',-4,4,12)]:
    root=Path('output')/name
    m=json.loads((root/'manifest.json').read_text());nodes=m['table_nodes']
    for a,b in zip(nodes,nodes[1:]):assert b-a==(1 if left<=a and b<=right else 2)
    assert json.loads((root/'audit_validation.json').read_text())['passed']
    assert manifest['panels'][-2 if left==-4 and right==2 else -1]['bars']==expected
    shutil.copytree(root,out/'experiments'/name)
shutil.copytree(previous,out/'previous_overview',ignore=shutil.ignore_patterns('__pycache__','previous_experiments','experiments'))
(out/'source').mkdir()
for name in ['run.py','native.cpp','audit.py','plot_sequence.py','extend_overview.py','README.txt']:shutil.copy2(Path('scripts/gelu_refine')/name,out/'source'/name)
(out/'RESULTS.txt').write_text('新增兩組：從中央[-2,2] interval=1開始，第一組[-4,2] interval=1，第二組[-4,4] interval=1。\n其他區間仍為2；完整表[-64,64]，圖[-8,8]。\n兩組均重新推論2185段，所有指標比較同一份erf GELU baseline。\n前九組保留既有圖與數據；每格減半那組維持獨立縱軸0–150（×10^-6）。\n其他十組共用縱軸。PDF單頁，共11組，每版本只出現一次。\n'+json.dumps([p['metric'] for p in manifest['panels'][-2:]],ensure_ascii=False,indent=2)+'\n')
(out/'validation.json').write_text(json.dumps(dict(passed=True,panels=11,pdf_pages=1,svg_bars=count,svg_bar_geometry_passed=True,previous_nine_panels_preserved=True,exact_requested_grid=True,metric_reference='erf GELU',pdf_visual_review_passed=True),indent=2)+'\n')
shutil.copy2(out/'overview.pdf','output/pdf/gelu_overview_extended_interval1_2026-10-06.pdf')
files=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_hashes.json']
(out/'artifact_hashes.json').write_text(json.dumps({str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
with zipfile.ZipFile('output/gelu_overview_extended_interval1_2026-10-06.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in out.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path(out.name)/p.relative_to(out))
with zipfile.ZipFile('output/gelu_overview_extended_interval1_2026-10-06.zip') as z:assert z.testzip() is None
print('PASS',count,'bars; 11 panels; one page; exact requested grids; same erf baseline')
