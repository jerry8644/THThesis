import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from random import Random
import re
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from activation_inputs.runner import prepare_activation_inputs
from config.reader import parse_config
from proving.halo2.runner import prepare_hermite_batch_request, prepare_public_io_request
from proving.runner import prepare_circuit_inputs
from proving.zktorch.runner import (
    SOURCE as YC_ZKTORCH_SOURCE, FoldWorker, build_official_worker, load_yc_inputs, prepare_official_inputs,
)
from tables.runner import write_experiment_table

from .report_results import _read_experiment, run_name_stem, write_report


_SCHEME = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT = _SCHEME.parent / "output"
_DEFAULT_ZKTORCH_CHALLENGE = _SCHEME.parents[2] / "output/zktorch-yc-sf8-2026-12-09/challenge_0018"
_DEFAULT_ZKTORCH_CHALLENGE_SHA256 = "32105782a070d5d998b6dedef81c12b68f6a7b86f6bec44c390209a5ea016731"
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def prepare_halo2_input(config, inputs, table):
    """Return the circuit request and placement for a Halo2 experiment group."""
    prepared, _, _ = prepare_circuit_inputs(config, inputs, table, *table["settings"]["input_range"])
    prepare_request = (prepare_public_io_request if config["framework"]["name"] == "th"
                       else prepare_hermite_batch_request)
    return prepare_request(prepared), prepared["circuit_layout"]


def run_experiments(plan_path, *, output_root=_DEFAULT_OUTPUT, report_output=None, compare_measurements=True,
                    prepare_input=prepare_halo2_input):
    """Run a frozen single-group or interleaved experiment plan."""
    plan_path = Path(plan_path).resolve()
    return _run_plan(
        json.loads(plan_path.read_bytes()), plan_path.parent, output_root=output_root,
        report_output=report_output, compare_measurements=compare_measurements, prepare_input=prepare_input,
    )


def _plan_from_configs(configs, *, warmups, rounds, threads, seed, challenge, config_root=None):
    groups = []
    parameters = None
    if config_root is not None:
        config_root = config_root.resolve()
    for index, path in enumerate(configs, 1):
        resolved = path.resolve()
        if config_root is not None and not path.is_absolute():
            from_config_root = (config_root / path).resolve()
            if from_config_root.is_file() or not resolved.is_relative_to(config_root):
                resolved = from_config_root
        if config_root is not None and not resolved.is_relative_to(config_root):
            raise ValueError(f"設定檔必須放在 {config_root} 底下：{path}")
        path = resolved
        framework = parse_config(path.read_text(encoding="utf-8-sig"))["framework"]["name"]
        group = {"id": f"config-{index}", "config_path": str(path), "warmups": warmups, "rounds": rounds}
        if framework in ("zktorch", "zktorch_direct_map"):
            if parameters is None:
                file = challenge.resolve() if challenge is not None else _DEFAULT_ZKTORCH_CHALLENGE
                if not file.is_file():
                    raise ValueError(f"zkTorch challenge not found: {file}; provide --challenge")
                digest = _sha256(file) if challenge is not None else _DEFAULT_ZKTORCH_CHALLENGE_SHA256
                parameters = {"path": str(file), "sha256": digest}
            group["parameters"] = parameters
        groups.append(group)
    if challenge is not None and parameters is None:
        raise ValueError("--challenge requires a zkTorch config")
    order = [group["id"] for group in groups] * (warmups + rounds)
    return {"groups": groups, "order": order, "threads": threads, "seed": seed}


def _run_plan(plan, base, *, output_root, report_output, compare_measurements, prepare_input=prepare_halo2_input):
    groups, order = _schedule(plan)
    root = Path(output_root).resolve()
    execution_id = uuid4().hex
    extra_report = Path(report_output).absolute() if report_output is not None else None
    if extra_report is not None and (extra_report.exists() or extra_report.is_symlink()):
        raise FileExistsError(f"A report already exists: {extra_report}")
    root.mkdir(parents=True, exist_ok=True)
    reports = {name: {"status": "pending", "rounds": []} for name in groups}
    resolved = {}
    activations = {}

    with TemporaryDirectory(prefix=".f19-", dir=root) as temporary, ExitStack() as workers:
        scratch = Path(temporary)
        for name, group in groups.items():
            try:
                resolved[name] = _prepare_group(group, base, scratch, activations, plan.get("seed", 7), prepare_input)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                _failure(reports[name], "prepare", error)

        frozen = {
            name: {"framework": value["framework"], "model": value["inputs"]["model"],
                   "input_source": value["inputs"]["input_source"],
                   "token_positions": [token["position"] for token in value["inputs"]["tokens"]],
                   "config_sha256": _sha256(value["directory"] / "config.jsonc"),
                   "input_sha256": _sha256(value["directory"] / "activation_inputs.json")}
            for name, value in resolved.items()
        }
        if resolved:
            executables = {}
            for native in (False, True):
                pending = [name for name, setup in resolved.items() if (setup["framework"] == "zktorch") == native]
                if not pending:
                    continue
                try:
                    executables[native] = build_official_worker(scratch) if native else _build_worker()
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    for name in pending:
                        _failure(reports[name], "backend", error)
            _run_rounds(groups, order, reports, resolved, workers, executables, root, plan.get("threads", 4), execution_id)

    result = {"schema_version": 1, "passed": all(row["status"] == "passed" for row in reports.values()),
              "groups": reports}
    records = list(_read_experiment(plan, {"order": order, "groups": frozen}, result, execution_id, []))
    report_directories = _publish_reports(root, reports, records, compare_measurements)
    if extra_report is not None:
        write_report(records, extra_report, compare_measurements=compare_measurements)
    if not report_directories and extra_report is None:
        extra_report = root / "_failed" / execution_id / "report"
        write_report(records, extra_report, compare_measurements=compare_measurements, include_json=False)
    result["report_directory"] = str(extra_report or report_directories[0])
    return result


def _publish_reports(root, reports, records, compare_measurements):
    completed = [group for group in reports.values() if group["status"] == "passed"]
    if not completed:
        return []
    report_directories = []
    with TemporaryDirectory(prefix=".report-", dir=root) as temporary:
        scratch = Path(temporary)
        report = scratch / "report"
        write_report(records, report, compare_measurements=compare_measurements, include_json=False)
        for index, group in enumerate(completed):
            destination = Path(group["directory"]).parent / "report"
            staged = copytree(report, scratch / str(index))
            staged.rename(destination)
            group["report_directory"] = str(destination)
            report_directories.append(destination)
    return report_directories


def _schedule(plan):
    groups = {}
    for group in plan["groups"]:
        name = group["id"]
        if not _RUN_ID.fullmatch(name) or name in groups:
            raise ValueError("group ids must be unique and use letters, digits, underscores or hyphens")
        warmups, rounds = group["warmups"], group["rounds"]
        if type(warmups) is not int or warmups < 0 or type(rounds) is not int or rounds < 1:
            raise ValueError("each group needs a nonnegative warmup count and at least one measured round")
        groups[name] = group
    if not groups or type(plan.get("threads", 4)) is not int or plan.get("threads", 4) < 1:
        raise ValueError("the plan requires at least one group and a positive thread count")
    expected = Counter({name: group["warmups"] + group["rounds"] for name, group in groups.items()})
    order = plan.get("order", list(expected.elements()))
    if not isinstance(order, list) or Counter(order) != expected:
        raise ValueError("the order must contain each group's exact warmup and measured round count")
    return groups, order


def _prepare_group(group, base, scratch, activations, seed, prepare_input):
    removed = {"k", "expected_domain_rows", "key_directory"}.intersection(group)
    if removed:
        raise ValueError(f"remove obsolete experiment settings: {', '.join(sorted(removed))}")
    config_bytes = (base / group["config_path"]).read_bytes()
    config = parse_config(config_bytes.decode("utf-8-sig"))
    framework = config["framework"]
    name = framework["name"]
    if name == "zktorch_direct_map":
        name = "zktorch"
    if name not in ("th", "yc", "zktorch"):
        raise ValueError(f"no proving worker is connected for framework {name!r}")
    if "k" in config or "k" in framework:
        raise ValueError("remove k from the config; the circuit selects its capacity")
    parameters = {}
    if name == "zktorch":
        challenge = group["parameters"]
        parameters = {"params": base / challenge["path"], "params_sha256": challenge["sha256"]}
    elif "parameters" in group:
        raise ValueError("remove parameters from TH and YC plans; the circuit generates them at its selected k")
    source = (config["model"], json.dumps(config["input_source"], sort_keys=True))
    if source not in activations:
        if config["input_source"]["dataset"] == YC_ZKTORCH_SOURCE:
            if name != "zktorch":
                raise ValueError("the YC zkTorch reference source requires the zkTorch framework")
            activations[source] = load_yc_inputs(config)
        else:
            activations[source] = prepare_activation_inputs(config, Random(seed))
    inputs = activations[source]
    if inputs is None:
        raise ValueError("the configured source did not provide the requested token count")

    directory = scratch / group["id"]
    directory.mkdir()
    if name == "zktorch":
        request, layout = prepare_official_inputs(directory, config, inputs)
    else:
        table_path = scratch / f"table-{group['id']}.json"
        table_config = {**config, "framework": {**framework, "coefficient_table_path": str(table_path)}}
        table = json.loads(write_experiment_table(table_config).read_bytes())
        request, placement = prepare_input(config, inputs, table)
        layout = _record_layout(name, placement, request)
    (directory / "config.jsonc").write_bytes(config_bytes)
    _write_json(directory / "activation_inputs.json", inputs)
    _write_json(directory / "circuit_input.json", request)
    return {
        "framework": name, "config": config, "inputs": inputs, "directory": directory, "layout": layout,
        "keys": directory.with_suffix(".keys"), **parameters,
    }


def _run_rounds(groups, order, reports, resolved, workers, executables, root, threads, execution_id):
    processes = {}
    prepared = {}
    seen = Counter()
    for sequence, name in enumerate(order, start=1):
        report = reports[name]
        seen[name] += 1
        if report["status"] == "failed":
            continue
        group = groups[name]
        setup = resolved[name]
        warmup = seen[name] <= group["warmups"]
        round_number = seen[name] if warmup else seen[name] - group["warmups"]
        try:
            if name not in processes:
                native = setup["framework"] == "zktorch"
                worker_type = FoldWorker if native else _Worker
                worker = workers.enter_context(worker_type(executables[native], setup, threads))
                ready = worker.receive()
                if ready["keys_reused"] is not False:
                    raise RuntimeError("each experiment group requires a fresh key setup")
                processes[name], prepared[name] = worker, ready
            row = processes[name].round(sequence)
            if row["sequence"] != sequence or row["verified"] is not True or row["proof"] != f"proof-{sequence:03}.bin":
                raise RuntimeError("the worker did not verify the scheduled round")
            report["rounds"].append({**row, "round": round_number, "warmup": warmup})
            if seen[name] == group["warmups"] + group["rounds"]:
                destination = _publish(setup, prepared[name], report["rounds"], root, threads, name, execution_id)
                report.update({"status": "passed", "directory": str(destination), "k": prepared[name]["k"]})
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            _failure(report, "warmup" if warmup else "measured", error, round=round_number, sequence=sequence)


def _build_worker():
    manifest = _SCHEME / "proving/halo2/Cargo.toml"
    result = subprocess.run(
        ["cargo", "build", "--locked", "--release", "--bin", "experiment", "--manifest-path", str(manifest),
         "--message-format=json"], capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "Halo2 worker build failed")
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact" and message["target"]["name"] == "experiment":
            if message.get("executable"):
                return message["executable"]
    raise RuntimeError("the Halo2 experiment executable was not found")


class _Worker:
    def __init__(self, executable, setup, threads):
        self.log = setup["directory"].with_suffix(".stderr")
        with self.log.open("w", encoding="utf-8") as errors:
            self.process = subprocess.Popen(
                [executable, setup["framework"], setup["directory"] / "circuit_input.json",
                 setup["keys"], setup["directory"]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True,
                env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
            )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            self.process.wait()
            details = self.log.read_text(encoding="utf-8").strip().splitlines()
            raise RuntimeError(details[-1] if details else f"proving worker exited with code {self.process.returncode}")
        return json.loads(line)

    def round(self, sequence):
        self.process.stdin.write(json.dumps({"sequence": sequence}) + "\n")
        self.process.stdin.flush()
        return self.receive()


def _record_layout(name, layout, request):
    public = layout["public_io"]["positions"]
    cells = request["cells"]
    positions = {
        "gelu": layout["activation_inputs"]["positions"],
        "conversion": layout.get("conversion_tables", {}).get("positions", []),
    }
    ranges = request.get("conversion_batch", {}).get("ranges", [])
    if name == "th":
        pairs = request["public_io"]["pairs"]
        by_input = {position["input_int"]: (table, position) for table, rows in positions.items() for position in rows}
        source_positions = [by_input[pair["input"]] for pair in pairs]
    else:
        pairs = request["rows"]
        source_positions = [("gelu", position) for position in positions["gelu"]]
    bindings = []
    for index, (pair, target, (table, source)) in enumerate(zip(pairs, public, source_positions, strict=True)):
        bindings.append({
            "input_index": index, "table": table, "row": source["row"], "column": source["slot"],
            "public_row": target["row"], "public_column": target["slot"],
            "input": pair["input"], "output": pair["output"],
        })
    digit_rows = request["settings"]["width"]
    tables = {
        "gelu": _dimensions(positions["gelu"]), "conversion": _dimensions(positions["conversion"]),
        "public_io": _dimensions(public), "hermite_lookup": {"rows": len(cells), "columns": 5, "entries": cells},
        "range_checks": [{"name": "offset_and_remainder_digits", "rows": digit_rows, "columns": 1}],
    }
    lookup_rows = max(len(cells), digit_rows)
    if name == "th":
        range_rows = len(ranges) + 1
        tables["range_checks"].append({"name": "conversion_subranges", "rows": range_rows, "columns": 4})
        lookup_rows = max(lookup_rows, range_rows)
    return {
        "schema_version": 1, "framework": name, "input_count": len(bindings), "tables": tables,
        "capacity": {"layout_used_rows": layout["used_rows"], "lookup_rows": lookup_rows},
        "public_bindings": bindings,
    }


def _dimensions(positions):
    return {"rows": max((row["row"] + 1 for row in positions), default=0),
            "columns": max((row["slot"] + 1 for row in positions), default=0)}


def _publish(setup, ready, rounds, root, threads, group_id, execution_id):
    directory = setup["directory"]
    layout = setup["layout"]
    capacity = layout["capacity"]
    if ready["k"] is not None:
        selected = 2**ready["k"]
        reserved = selected - ready["usable_rows"]
        capacity.update({
            "reserved_rows": reserved, "required_rows": max(capacity["layout_used_rows"], capacity["lookup_rows"] + 1) + reserved,
            "selected_rows": selected, "k": ready["k"], "usable_rows": ready["usable_rows"],
        })
    _write_json(directory / "circuit_layout.json", layout)
    files = ["config.jsonc", "activation_inputs.json", "circuit_input.json", "circuit_layout.json", "params.bin"]
    if setup["framework"] == "zktorch":
        files.extend(("zktorch.onnx", "zktorch-input.json"))
    else:
        files.append("verification_key.bin")
    _write_json(directory / "run_result.json", {
        "schema_version": 1, "framework": setup["framework"], "threads": threads, **ready,
        "execution": {"id": execution_id, "group_id": group_id},
        "rounds": [row for row in rounds if not row["warmup"]],
        "warmups": [row for row in rounds if row["warmup"]],
        "files_sha256": {name: _sha256(directory / name) for name in files},
    })
    settings = setup["config"]["framework"]
    stem = run_name_stem(setup["framework"], settings)
    return _publish_directory(root, f"{setup['inputs']['model']}-{stem}", directory)


def _publish_directory(parent, stem, source):
    number = 1
    while True:
        candidate = parent / f"{stem}-{number}"
        try:
            candidate.mkdir()
        except FileExistsError:
            number += 1
            continue
        destination = candidate / "run"
        try:
            source.rename(destination)
        except OSError:
            candidate.rmdir()
            raise
        return destination


def _failure(report, phase, error, **location):
    report.update({"status": "failed", "failure": {"phase": phase, "reason": str(error), **location}})


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")


def _print_text_summary(result):
    reports = set()
    for name, group in result["groups"].items():
        if group["status"] == "passed":
            print(f"實驗完成 {Path(group['directory']).parent.name}")
            print(f"run/    {group['directory']}")
            print(f"report/ {group['report_directory']}")
            reports.add(group["report_directory"])
        else:
            print(f"實驗失敗 {name}：{group['failure']['reason']}", file=sys.stderr)
    if result["report_directory"] not in reports:
        print(f"report/ {result['report_directory']}")


def main(*, prepare_input=prepare_halo2_input):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", nargs="?", type=Path)
    parser.add_argument("--config", action="extend", nargs="+", type=Path, help="Run one or more configs in the same batch.")
    parser.add_argument("--config-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--text-summary", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--warmups", type=int, help="Warmup rounds per config (default: 1).")
    parser.add_argument("--rounds", type=int, help="Measured rounds per config (default: 1).")
    parser.add_argument("--threads", type=int, help="Worker threads in config mode (default: 4).")
    parser.add_argument("--seed", type=int, help="Token sampling seed in config mode (default: 7).")
    parser.add_argument("--challenge", type=Path, help="Use this zkTorch challenge instead of the archived sf8 challenge.")
    parser.add_argument("--output-root", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--report-output", type=Path, help="Also export the full report to a separate directory.")
    parser.add_argument("--no-comparisons", action="store_true")
    args = parser.parse_args()
    if bool(args.plan) == bool(args.config):
        parser.error("choose a plan or one or more --config files")
    options = (args.warmups, args.rounds, args.threads, args.seed, args.challenge, args.config_root)
    output = {
        "output_root": args.output_root, "report_output": args.report_output,
        "compare_measurements": not args.no_comparisons,
        "prepare_input": prepare_input,
    }
    if args.config:
        try:
            plan = _plan_from_configs(
                args.config, warmups=1 if args.warmups is None else args.warmups,
                rounds=1 if args.rounds is None else args.rounds,
                threads=4 if args.threads is None else args.threads,
                seed=7 if args.seed is None else args.seed, challenge=args.challenge, config_root=args.config_root,
            )
            if args.config_root is not None:
                for group in plan["groups"]:
                    print(f"讀取設定檔 {group['config_path']}", file=sys.stderr)
            result = _run_plan(plan, Path.cwd(), **output)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    else:
        if any(option is not None for option in options):
            parser.error("set run options in the plan or use --config")
        result = run_experiments(args.plan, **output)
    if args.text_summary:
        _print_text_summary(result)
    else:
        print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
