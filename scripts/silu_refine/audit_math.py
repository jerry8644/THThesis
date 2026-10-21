"""Independent derivative checks and direct integration of every signed piece."""
import argparse,json
from pathlib import Path
import mpmath as mp
import run as runner
import run_intervals as integration
from plot_signed_grouped import segments_for_cell

def main():
 p=argparse.ArgumentParser();p.add_argument('--intervals',type=Path,required=True);a=p.parse_args()
 rows=json.loads((a.intervals/'integration_validation.json').read_text())['intervals']
 derivative_checks=0
 with mp.workdps(90):
  for x in [-64,-8,-4,-1,0,1,4,8,64]:
   for order in range(5):
    assert abs(integration.fd(mp.mpf(x),order)-mp.diff(integration.f,mp.mpf(x),order))<mp.mpf('1e-60')
    derivative_checks+=1
  roots=[mp.findroot(lambda x:integration.fd(x,4),bracket,solver='bisect',maxsteps=400) for bracket in [(1,1.5),(4,4.5)]]
  root_strings=[mp.nstr(x,75) for x in roots]
 checks=[dict(h=r['h'],left=r['left'],right=r['right'],**segments_for_cell(r,integration)) for r in rows]
 report=dict(passed=True,derivative_checks=derivative_checks,positive_fourth_derivative_roots=root_strings,root_completeness='See README.txt: monotone atanh vs strictly decreasing rational expression on two disjoint t intervals; no roots in between; symmetry yields four roots.',all_cells_independently_integrated=True,all_mae_reconstructed=True,cells=checks,source_sha256={f:runner.sha(runner.HERE/f) for f in ['audit_math.py','run_intervals.py','plot_signed_grouped.py']})
 runner.save(a.intervals/'signed_prevalidation.json',report)
 print(f'PASS: {derivative_checks} derivative checks and {len(checks)} independently integrated signed cells')
if __name__=='__main__':main()
