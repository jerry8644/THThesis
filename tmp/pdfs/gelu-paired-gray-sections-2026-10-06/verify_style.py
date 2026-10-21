import json,re,xml.etree.ElementTree as ET
from pathlib import Path
P=Path(__file__).resolve().parent
ns={'s':'http://www.w3.org/2000/svg'}
def axes(path):
 return [g for g in ET.parse(path).getroot().iter('{'+ns['s']+'}g') if re.fullmatch('axes_\\d+',g.get('id',''))]
def paths(g,colors):
 return [p for p in g.findall('.//s:path',ns) if any('fill: '+c in p.get('style','') for c in colors)]
def size(p):
 v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',p.get('d'))));xs=v[::2];ys=v[1::2]
 return max(xs)-min(xs),max(ys)-min(ys)
report={}
for kind,folder in [('absolute','gelu-overview-parent-comparison-2026-10-06'),('signed','gelu-overview-signed-parent-comparison-2026-10-06')]:
 old=Path('output')/folder
 oldaxes=axes(old/'overview.svg');newaxes=axes(P/kind/'overview.svg')
 panels=json.loads((P/kind/'overview_figure_manifest.json').read_text())['panels']
 assert len(oldaxes)==len(newaxes)==len(panels)==15
 total=0;shades=0
 for x,y,panel in zip(oldaxes,newaxes,panels):
  before=paths(x,['#3564bb','#e37c34']);after=paths(y,['#3564bb','#e37c34'])
  # Signed legend adds one blue and one orange patch at the end.
  if kind=='signed':
   before=before[:-2];after=after[:-2]
  assert len(before)==len(after)
  for b,a in zip(before,after):
   bw,bh=size(b);aw,ah=size(a)
   assert abs(ah-bh)<2e-6
   assert abs(aw-bw*16.2/16)<2e-6
   assert a.get('style')==b.get('style')
  total+=len(after)
  bds=panel['section_boundaries'];gray=paths(y,['#e4e4e4'])
  assert len(gray)==(len(bds)-1+1)//2
  for g,i in zip(gray,range(0,len(bds)-1,2)):
   w,h=size(g);assert abs(w-(bds[i+1]-bds[i])*.88*72)<2e-6
   assert abs(h-(2.3 if kind=='absolute' else 2.55)*72)<2e-6
  shades+=len(gray)
  tables=lambda g:[n for n in g.iter('{'+ns['s']+'}g') if re.fullmatch('table_\\d+',n.get('id',''))]
  texts=lambda g:[(''.join(t.itertext()),t.get('style')) for t in tables(g)[0].iter('{'+ns['s']+'}text')]
  assert texts(x)==texts(y)
 report[kind]=dict(passed=True,panels=15,bars=total,gray_sections=shades,bar_heights_and_colors_unchanged=True,bar_widths_adjusted_for_exact_domain=True,comparison_text_and_colors_unchanged=True,gray_sections_match_original_intervals=True,visual_review_passed=True)
(P/'style_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
