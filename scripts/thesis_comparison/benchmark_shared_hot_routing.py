"""Run the same compiled Hermite kernel with either full tables or direct tails."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import statistics
import subprocess

from benchmark_tail_specialized import ROOT, TAILS, read, save, sha, cell, direct

PRIOR = ROOT / "output/gelu-exp-specialized-vs-yc-2026-11-18"
CRATE = ROOT / "scripts/gelu_proof_bench"
SOURCE = CRATE / "src/bin/shared_hot_routing_bench.rs"
BINARY = CRATE / "target/release/shared_hot_routing_bench"
PARAMS = PRIOR / "params/k14.bin"


def prepare(h, out, archived):
    yc_path = PRIOR / "cases" / f"YC_h{h}.json"
    tail_path = PRIOR / "cases" / f"TH_h{h}.json"
    for path in (yc_path, tail_path):
        assert sha(path) == next(row["case_sha256"] for row in archived["entries"] if row["id"] == path.stem)
    yc, old = read(yc_path), read(tail_path)
    scale = 1 << yc["power"]
    width = scale >> yc["shift"]
    boundary = next(c["right_integer_threshold"] for c in read(TAILS)["configs"] if c["A"] == scale)
    assert [(i["kind"], i["x"]) for i in yc["inputs"]] == [(i["kind"], i["x"]) for i in old["inputs"]]
    assert Counter(i["kind"] for i in yc["inputs"]) == {1: 5000, 2: 5000}
    uniform = {(c["kind"], c["left"]): c for c in yc["cells"]}
    routed = []
    for descriptor in old["cells"]:
        kind, left, mode = (descriptor[key] for key in ("kind", "left", "mode"))
        if mode == 0:
            row = uniform[kind, left].copy()
            values = [row[k] for k in ("vl", "vr", "ml", "mr")]
            assert cell(kind, left, width, values, scale, 0, descriptor["lo"], descriptor["hi"]) == descriptor
        else:
            row = dict(kind=kind, left=left, vl=0, vr=0, ml=0, mr=0)
            if kind == 1 and mode == 1:
                assert descriptor["hi"] == -boundary and descriptor["lo"] == -64*scale
            elif kind == 1 and mode == 2:
                assert descriptor["lo"] == boundary and descriptor["hi"] == 64*scale
            else:
                assert kind == 2 and mode == 1 and descriptor["hi"] == -8*scale-1
        row["route"] = dict(lo=descriptor["lo"], hi=descriptor["hi"], tail=mode!=0, identity=mode==2)
        routed.append(row)
    candidate = dict(id=f"TH_shared_h{h}", routed=True, power=yc["power"], shift=yc["shift"],
                     cells=routed, inputs=old["inputs"], boundaries=old["boundary_inputs"])
    for item in candidate["inputs"] + candidate["boundaries"]:
        selected = [r for r in routed if r["kind"] == item["kind"] and r["route"]["lo"] <= item["x"] <= r["route"]["hi"]]
        assert len(selected) == 1
        r = selected[0]
        if r["route"]["tail"]:
            expected = item["x"] if r["route"]["identity"] else 0
        else:
            coeff = cell(r["kind"], r["left"], width, [r[k] for k in ("vl","vr","ml","mr")],scale,0,r["route"]["lo"],r["route"]["hi"])
            expected = direct(coeff,item["x"],scale)
        assert item["y"] == expected
    shutil.copy2(yc_path,out / yc_path.name)
    save(out/f"TH_h{h}.json",candidate)


def split_tails(h, out):
    original = read(out / f"TH_h{h}.json")
    # Distances range from 0 to capacity-1 inclusive. Each small group of
    # integer inputs can therefore use the same digit columns as YC.
    digits = (original["power"] - original["shift"] + 1 + 3) // 4
    capacity = 16 ** digits
    cells = []
    boundaries = {(i["kind"], i["x"]): i["y"] for i in original["boundaries"]}
    for row in original["cells"]:
        route = row["route"]
        if not route["tail"]:
            cells.append(row)
            continue
        for lo in range(route["lo"], route["hi"] + 1, capacity):
            hi = min(route["hi"], lo + capacity - 1)
            cells.append(dict(row, left=lo, route=dict(route, lo=lo, hi=hi)))
            for x in (lo, lo + 1, hi - 1, hi):
                if route["lo"] <= x <= route["hi"]:
                    y = x if route["identity"] else 0
                    assert boundaries.setdefault((row["kind"], x), y) == y
    tiled = dict(original, id=f"TH_tiled_h{h}", tiled_tails=True, cells=cells,
                 boundaries=[dict(kind=k,x=x,y=y) for (k,x),y in sorted(boundaries.items())])
    for kind in (1,2):
        bounds = [r["route"] for r in cells if r["kind"] == kind]
        assert all(b["hi"] - b["lo"] < capacity for b in bounds)
        assert all(a["hi"] + 1 == b["lo"] for a,b in zip(bounds,bounds[1:]))
    save(out / f"Tiled_h{h}.json", tiled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--compare-tiles", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    prior = read(PRIOR/"plan.json")
    assert sha(PARAMS) == prior["params_sha256"]
    hs = [0.5,0.25]
    for h in hs:
        prepare(h,out,prior)
    # Counterbalance method and interval order, serial independent processes.
    order = [(1,.5,"YC"),(1,.5,"TH"),(1,.25,"TH"),(1,.25,"YC"),
             (2,.25,"YC"),(2,.25,"TH"),(2,.5,"TH"),(2,.5,"YC")]
    methods = ["YC", "TH"]
    if args.compare_tiles:
        for h in hs:
            split_tails(h, out)
        methods.append("Tiled")
        order = []
        # One rotation per round: every method runs first, middle and last.
        for index in range(3):
            for h in (hs if index % 2 == 0 else list(reversed(hs))):
                rotated = methods[index:] + methods[:index]
                for method in (rotated if h == 0.5 else list(reversed(rotated))):
                    order.append((index+1,h,method))
    cases={p.name:sha(p) for p in out.glob("*_h*.json")}
    plan=dict(order=order,cases=cases,source=sha(SOURCE),binary=sha(BINARY),parameters=sha(PARAMS),
              threads=4,warmups=1,formal_per_process=1,approved_config=sha(TAILS))
    save(out/"plan.json",plan)
    shutil.copy2(SOURCE,out/SOURCE.name)
    shutil.copy2(__file__,out/Path(__file__).name)
    def call(action,h,method,target):
        path=out/f"{method}_h{h}.json"
        assert sha(path)==cases[path.name] and sha(BINARY)==plan["binary"]
        with (out/f"{target.name}.{action}.log").open("w") as log:
            subprocess.run([BINARY,action,path,target,PARAMS],env=dict(os.environ,RAYON_NUM_THREADS="4"),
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
        if args.compare_tiles:
            for baseline in ("YC", "TH"):
                row["tiled_vs_" + baseline] = {
                    key: 100 * (row["Tiled"][key] / row[baseline][key] - 1)
                    for key in ("seconds", "peak_MiB")
                }
        summary.append(row)
    save(out/"summary.json",dict(rows=summary,verified_proofs=2*len(records),inputs_per_proof=10000,k=14))
    print(summary,flush=True)


if __name__=="__main__":
    main()
