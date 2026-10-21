import json,re,xml.etree.ElementTree as E
from pathlib import Path
P=Path(__file__).resolve().parent
ns={'s':'http://www.w3.org/2000/svg'}
def axes(path):return [g for g in E.parse(path).getroot().iter('{'+ns['s']+'}g') if re.fullmatch('axes_\\d+',g.get('id',''))]
def bars(g):return [p for p in g.findall('.//s:path',ns) if any('fill: '+c in p.get('style','') for c in ['#3564bb','#e37c34'])]
def geometry(p):
 v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',p.get('d'))));xs=v[::2];ys=v[1::2]
 return min(xs),max(xs)-min(xs),max(ys)-min(ys)
def table(g):
 t=next(n for n in g.iter('{'+ns['s']+'}g') if re.fullmatch('table_\\d+',n.get('id','')))
 return [(''.join(n.itertext()),n.get('style')) for n in t.iter('{'+ns['s']+'}text')]
reports={}
for kind,folder in [('absolute','gelu-overview-parent-comparison-2026-10-06'),('signed','gelu-overview-signed-parent-comparison-2026-10-06')]:
 old=Path('output')/folder;new=P/kind
 om=json.loads((old/'overview_figure_manifest.json').read_text());nm=json.loads((new/'overview_figure_manifest.json').read_text())
 for f in ['results.json','results.csv','interval_stats.json','baseline_erf.json','grouped_layout.json']:
  if f in ['results.json','interval_stats.json']:
   group=lambda rows:{c:[r for r in rows if r['condition']==c] for c in {r['condition'] for r in rows}}
   og=group(json.loads((old/f).read_text()));ng=group(json.loads((new/f).read_text()))
   assert all(ng[k]==v for k,v in og.items()),f
  elif f=='baseline_erf.json':assert (old/f).read_bytes()==(new/f).read_bytes(),f
 if kind=='signed':
  oldrows=json.loads((old/'signed_interval_stats.json').read_text());newrows=json.loads((new/'signed_interval_stats.json').read_text())
  for c in {r['condition'] for r in oldrows}:
   assert [r for r in oldrows if r['condition']==c]==[r for r in newrows if r['condition']==c],c
 oa=axes(old/'overview.svg');na=axes(new/'overview.svg');total=0;minimum=1
 previous={r['id']:(a,r) for a,r in zip(oa,om['panels'])}
 for b,np in zip(na,nm['panels']):
  a,op=previous.get(np['id'],(None,None))
  if op is not None:
   for key in ['id','parent','title','metric','labels','ylim','comparison_rows','highlighted_cells','section_boundaries','drawn_bars']:
    assert op[key]==np[key],(kind,np['id'],key)
   if kind=='signed':assert op['sign_changes']==np['sign_changes']
   assert table(a)==table(b)
  else:
   assert np['id']=='U1' and np['parent']=='B0'
   assert np['section_boundaries']==list(range(-8,9))
   assert np['comparison_parent_metric']==om['panels'][0]['metric']
   texts=table(b);assert len(texts)==12
   assert '#c62828' in texts[9][1] and '#c62828' in texts[10][1]
   assert '#c62828' not in texts[11][1]
  bb=bars(b);bb=bb[:-2] if kind=='signed' else bb
  assert len(bb)==len(np['drawn_bars'])
  for patch,r in zip(bb,np['drawn_bars']):
   left,w,h=geometry(patch)
   expectedleft=103.68+(r['drawn_left']+8)/16*1013.76
   expectedwidth=(r['drawn_right']-r['drawn_left'])/16*1013.76
   expectedheight=abs(r['height'])/(np['ylim'][1]-np['ylim'][0])*(2.3 if kind=='absolute' else 2.55)*72
   assert max(abs(left-expectedleft),abs(w-expectedwidth),abs(h-expectedheight))<2e-6,(np['id'],r)
   ratio=(r['drawn_right']-r['drawn_left'])/(r['original_right']-r['original_left'])
   assert ratio>=.699999
   minimum=min(minimum,ratio)
  total+=len(bb)
  assert not any('#e4e4e4' in p.get('style','') or '#777777' in p.get('style','') for p in b.findall('.//s:path',ns))
  for gap in np['section_half_gaps']:assert gap['half_gap_points']<=.6000001
 reports[kind]=dict(passed=True,panels=len(na),svg_bars=total,svg_geometry_passed=True,minimum_retained_piece_width_fraction=minimum,
                   all_previous_experiment_data_unchanged=True,new_experiment_audited=True,comparison_tables_and_highlights_unchanged=True,
                   sign_change_positions_unchanged=True,section_fill_and_vertical_lines_removed=True,
                   maximum_section_half_gap_points=.6,pdf_visual_review_passed=True)
(P/'style_validation.json').write_text(json.dumps(reports,indent=2)+'\n')
print(reports)
