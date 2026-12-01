"""Compare the prefix-only circuit against the original YC executable, serially."""
import argparse
import os
from pathlib import Path
import shutil
import statistics
import subprocess

from benchmark_shared_hot_routing import PRIOR, CRATE, PARAMS, prepare, read, save, sha, TAILS, BINARY as YC_BINARY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact", action="store_true", help="Pack routing into YC's existing fixed table columns")
    args = parser.parse_args()
    name = "tail_compact_crossing_bench" if args.compact else "tail_prefix_crossing_bench"
    source = CRATE / "src/bin" / (name + ".rs")
    candidate_binary = CRATE / "target/release" / name
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    prior = read(PRIOR/"plan.json")
    assert sha(PARAMS) == prior["params_sha256"]
    hs = [0.5,0.25]
    for h in hs:
        prepare(h,out,prior)
    methods = ["YC","TH"]
    order = []
    for turn in range(4):
        for h in (hs if turn % 2 == 0 else reversed(hs)):
            pair = methods if (turn % 2 == 0) == (h == .5) else reversed(methods)
            order.extend((turn+1, h, method) for method in pair)
    cases={p.name:sha(p) for p in out.glob("*_h*.json")}
    plan=dict(order=order,cases=cases,source=sha(source),binary=sha(candidate_binary),parameters=sha(PARAMS),
              yc_binary=sha(YC_BINARY), descriptive_parity_margin_percent=5, threads=4,warmups=1,formal_per_process=1,approved_config=sha(TAILS))
    save(out/"plan.json",plan)
    shutil.copy2(source,out/source.name)
    shutil.copy2(__file__,out/Path(__file__).name)
    def call(action,h,method,target):
        path=out/f"{method}_h{h}.json"
        assert sha(path)==cases[path.name] and sha(candidate_binary)==plan["binary"]
        with (out/f"{target.name}.{action}.log").open("w") as log:
            binary = YC_BINARY if method == "YC" else candidate_binary
            assert sha(binary) == plan["yc_binary" if method == "YC" else "binary"]
            subprocess.run([binary,action,path,target,PARAMS],env=dict(os.environ,RAYON_NUM_THREADS="4"),
                           check=True,stdout=log,stderr=subprocess.STDOUT)
    for h in hs:
        for method in methods:
            target=out/f"check_{method}_{h}"
            call("check",h,method,target)
            info=read(target/"checks.json")
            assert info["passed"]
            print("check",method,h,info["advice_columns"],info["lookup_arguments"],flush=True)
    records=[]
    for turn,h,method in order:
        target=out/f"round{turn}_{method}_{h}"
        call("bench",h,method,target)
        call("verify",h,method,target)
        assert read(target/"independent_verification.json")["proofs"]==2
        assert read(target/"public.json")==read(out/f"{method}_h{h}.json")["inputs"]
        run=read(target/"timing.json")
        assert run["inputs"]==10000 and run["k"]==14
        for j,t in enumerate(run["trials"]):
            assert t["verified"] and t["wrong_output_rejected"] and t["corrupt_proof_rejected"]
            trace=read(target/f"trial_{j}_rss.json")
            assert max(v for _,v in trace)==t["peak_rss_bytes"] and trace[-1][0]==t["seconds"]
        trial=run["trials"][1]
        record=dict(round=turn,h=h,method=method,seconds=trial["seconds"],peak_MiB=trial["peak_rss_bytes"]/2**20,
                    columns=run["advice_columns"],degree=run["degree"],table_rows=[run["gelu_table_rows"],run["exp_table_rows"]])
        records.append(record)
        save(out/"trials.json",records)
        print(record,flush=True)
    summary=[]
    for h in hs:
        row=dict(interval=h)
        for method in methods:
            rs=[r for r in records if r["method"]==method and r["h"]==h]
            row[method]={key:statistics.median(r[key] for r in rs) for key in ("seconds","peak_MiB")}
            row[method]["columns"]=rs[0]["columns"]
        for key in ("seconds","peak_MiB"):
            row[key+"_change_percent"]=100*(row["TH"][key]/row["YC"][key]-1)
        summary.append(row)
    save(out/"summary.json",dict(rows=summary,verified_proofs=2*len(records),inputs_per_proof=10000,k=14))
    print(summary,flush=True)


if __name__=="__main__":
    main()
