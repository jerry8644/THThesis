"""Run each configured refinement independently from the verified h=2 reference."""
import argparse,csv,json,subprocess,sys,shutil
from pathlib import Path
import run as runner

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args();out=args.output.resolve();assert not out.exists(),'Use a new output directory'
    specs=json.loads(args.config.read_text())['experiments']
    assert len({s['id'] for s in specs})==len(specs)
    for s in specs:runner.grid(2,s['sections'])
    out.mkdir(parents=True);shutil.copy2(args.config,out/'batch_config.json')
    here=Path(__file__).resolve().parent;rows=[]
    runner.save(out/'batch_manifest.json',dict(status='running',origin='B0',independent=True,metric_reference='erf GELU',experiments=specs))
    for s in specs:
        directory=out/s['id'];cmd=[sys.executable,str(here/'run.py'),'--threads',str(args.threads),'--output',str(directory)]
        cmd.extend('--section='+section for section in s['sections'])
        print(f'START {s["id"]}: {s["title"]}; independent B0',flush=True)
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,str(here/'audit.py'),str(directory)],check=True)
        m=json.loads((directory/'manifest.json').read_text());assert m['parent_directory'] is None and m['metric_baseline_directory'] is None
        nodes=m['table_nodes'];assert list(nodes)==runner.grid(2,s['sections']).tolist()
        r=json.loads((directory/'results.json').read_text())[-1]
        rows.append(dict(id=s['id'],title=s['title'],**r));runner.save(out/'results.json',rows)
        print(f'COMPLETE {s["id"]}: PPL={r["ppl"]:.8f}, erf delta={r["delta_ppl_pct"]:+.6f}%, top1={r["last_token_top1_match_pct"]:.4f}%',flush=True)
    with (out/'results.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    runner.save(out/'batch_manifest.json',dict(status='complete',origin='B0',independent=True,metric_reference='erf GELU',experiments=specs,full_variant_inferences=len(specs),all_audits_passed=True))
    print('ALL INDEPENDENT EXPERIMENTS PASSED',flush=True)
if __name__=='__main__':main()
