"""Create and audit both SiLU figures after complete model inference."""
import argparse,shutil,subprocess,sys
from pathlib import Path
import run as runner

def main():
 p=argparse.ArgumentParser();p.add_argument('--date',default='2026-10-13');args=p.parse_args();date=args.date
 root=runner.ROOT;stem=f'silu-llama32-1b';prefix=root/'output'
 experiments=prefix/f'{stem}-uniform-{date}';intervals=prefix/f'{stem}-intervals-{date}'
 shared=prefix/f'{stem}-overview-input-{date}';absolute=prefix/f'{stem}-overview-absolute-{date}';signed=prefix/f'{stem}-overview-signed-{date}'
 def call(name,*args):subprocess.run([sys.executable,str(runner.HERE/name),*map(str,args)],check=True,cwd=root)
 call('prepare_overview.py','--experiments',experiments,'--intervals',intervals,'--output',shared)
 call('plot_grouped.py','--source',shared,'--layout',shared/'grouped_layout.json','--output',absolute)
 call('plot_signed_grouped.py','--source',absolute,'--base-pdf',absolute/'overview.pdf','--integration-source',runner.HERE/'run_intervals.py','--output',signed)
 for source in [absolute,signed]:call('audit_overview_geometry.py','--source',source)
 absolute_pdf=prefix/'pdf'/f'silu_llama32_1b_overview_parent_comparison_{date}.pdf'
 signed_pdf=prefix/'pdf'/f'silu_llama32_1b_overview_signed_parent_comparison_{date}.pdf'
 assert not absolute_pdf.exists() and not signed_pdf.exists(),'Do not overwrite delivered figures'
 # Validate source PDFs before placing the final copies.
 call('check_overview_alignment.py','--absolute-source',absolute,'--signed-source',signed,'--absolute-pdf',absolute/'overview.pdf','--signed-pdf',signed/'overview.pdf','--output',shared/'prepublish_alignment.json')
 shutil.copy2(absolute/'overview.pdf',absolute_pdf);shutil.copy2(signed/'overview.pdf',signed_pdf)
 call('check_overview_alignment.py','--absolute-source',absolute,'--signed-source',signed,'--absolute-pdf',absolute_pdf,'--signed-pdf',signed_pdf,'--output',prefix/f'silu_llama32_1b_overview_pair_alignment_{date}.json')
 runner.save(shared/'workflow_source_hashes.json',{f.name:runner.sha(f) for f in runner.HERE.iterdir() if f.suffix in ['.py','.cpp','.txt']})
 print('BOTH FIGURES PASSED:',absolute_pdf,signed_pdf,flush=True)
if __name__=='__main__':main()
