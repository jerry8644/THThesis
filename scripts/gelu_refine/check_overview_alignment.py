"""Verify that the absolute and signed GELU overviews describe the same experiments."""
import argparse, hashlib, json, re
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--absolute-source',type=Path,default=ROOT/'output/gelu-overview-parent-comparison-2026-10-06')
    p.add_argument('--signed-source',type=Path,default=ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06')
    p.add_argument('--absolute-pdf',type=Path,default=ROOT/'output/pdf/gelu_overview_parent_comparison_2026-10-06.pdf')
    p.add_argument('--signed-pdf',type=Path,default=ROOT/'output/pdf/gelu_overview_signed_parent_comparison_2026-10-06.pdf')
    p.add_argument('--output',type=Path,default=ROOT/'output/gelu_overview_pair_alignment_2026-10-06.json')
    args=p.parse_args()
    a=read(args.absolute_source/'overview_figure_manifest.json')
    b=read(args.signed_source/'overview_figure_manifest.json')
    assert a['groups']==b['groups'] and a.get('aliases',[])==b.get('aliases',[])
    assert a['baseline_ppl']==b['baseline_ppl'] and a['plot_domain']==b['plot_domain']
    assert len(a['panels'])==len(b['panels'])
    keys=['id','parent','group','title','metric','labels','independent_y_axis',
          'comparison_parent_id','comparison_parent_metric','comparison_rows','highlighted_cells']
    if 'section_style' in a['panels'][0] or 'section_style' in b['panels'][0]:
        keys+=['section_style','section_boundaries','x_tick_labels']
    if 'x_tick_positions' in a['panels'][0] or 'x_tick_positions' in b['panels'][0]:
        keys+=['x_tick_positions','minor_section_tick_positions']
    for absolute,signed in zip(a['panels'],b['panels']):
        assert absolute.get('plot_domain',a['plot_domain'])==signed.get('plot_domain',b['plot_domain'])
        for key in keys:
            assert absolute[key]==signed[key],f'Misaligned {absolute["id"]}: {key}'
        assert absolute['bars']==signed['original_cells']
    for name in ['baseline_erf.json','results.json','results.csv','interval_stats.json','grouped_layout.json']:
        assert (args.absolute_source/name).read_bytes()==(args.signed_source/name).read_bytes(),name
    assert sha(args.absolute_pdf)==sha(args.absolute_source/'overview.pdf')
    assert sha(args.signed_pdf)==sha(args.signed_source/'overview.pdf')
    assert b['source_pdf_sha256']==sha(args.absolute_pdf),'Signed plot references a different absolute PDF'
    texts=[]
    for path in [args.absolute_pdf,args.signed_pdf]:
        pdf=PdfReader(path);assert len(pdf.pages)==1
        texts.append(pdf.pages[0].extract_text())
    # Check the actual PDF tables, not just the saved manifest.
    tables=lambda text:re.findall(r'^(?:起點|結果) .+$',text,re.M)
    assert tables(texts[0])==tables(texts[1])
    assert len(tables(texts[0]))==2*len(a['panels'])
    for panel in a['panels']:
        normalize=lambda text:re.sub(r'\s+','',text)
        for text in texts:assert normalize(panel['title']) in normalize(text)
    report=dict(passed=True,panels=len(a['panels']),groups=len(a['groups']),
                same_order_groups_parents_intervals=True,same_model_metrics=True,
                same_comparison_tables_and_highlight_rules=True,actual_pdf_tables_matched=True,
                data_files_identical=True,signed_source_pdf_hash_verified=True,
                absolute_pdf=str(args.absolute_pdf.resolve()),signed_pdf=str(args.signed_pdf.resolve()),
                absolute_pdf_sha256=sha(args.absolute_pdf),signed_pdf_sha256=sha(args.signed_pdf))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(f'PASS: both PDFs align across {len(a["panels"])} experiments and {len(a["groups"])} groups')

if __name__=='__main__':main()
