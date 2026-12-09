import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from unicodedata import east_asian_width
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from config.reader import parse_config


_CARGO_MANIFEST = Path(__file__).resolve().parents[1] / "proving/halo2/Cargo.toml"
_ROUND_METRICS = ("proving_time", "verification_time", "proof_size")
_SETTINGS = ("input_scale", "output_scale", "coefficient_scale", "interval", "input_range")
_PER_ROW_SETTINGS = (
    "activation_per_row", "conversion_per_row", "coefficient_lookup_table_per_row",
    "public_io_per_row", "range_table_per_row", "direct_map_per_row",
)
_VERIFIED_STATUSES = ("run_verified", "verified")
_EXCEL_TEMPLATE = Path(__file__).with_name("report_template.xlsx")
_EXCEL_GROUPS = ("experiment", "scale", "per_row", "layout", "timing", "proof", "verification")
_EXCEL_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_EXCEL_SHEET = "xl/worksheets/sheet1.xml"
_EXCEL_TEXT_CLEANUP = dict.fromkeys(code for code in range(32) if code not in (9, 10, 13))


def run_name_stem(framework, settings):
    if framework == "zktorch":
        layout = "direct-map"
    else:
        layout = f"gelu{settings['activation_per_row']}"
        if framework == "th":
            layout += f"-conv{settings['conversion_per_row']}"
    return f"{layout}-scale{settings['input_scale']}"


def report_results(batches, verifications, destination, *, runs=(), compare_measurements=True):
    """Summarize verified experiment rounds and optionally match archived independent receipts."""
    receipts = [(Path(path).resolve(), _read_json(Path(path))) for path in verifications]
    groups = [group for batch in batches for group in _read_batch(Path(batch).resolve(), receipts)]
    groups.extend(_read_saved_run(Path(directory).resolve(), receipts) for directory in runs)
    return write_report(groups, destination, compare_measurements=compare_measurements)


def write_report(groups, destination, *, compare_measurements=True, include_json=True):
    if not groups:
        raise ValueError("a report needs at least one experiment group")
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"A report already exists: {destination}")
    report = {
        "schema_version": 1,
        "groups": groups,
        "comparisons": _compare_groups(groups) if compare_measurements else [],
    }
    if not compare_measurements:
        report["measurement_note"] = "本報告只列各組的原始量測摘要。"
    rows = _report_rows(report)
    destination.mkdir(parents=True)
    if include_json:
        (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(destination / "comparison.csv", rows)
    _write_xlsx(destination / "comparison.xlsx", rows)
    (destination / "SUMMARY.md").write_text(_summary(rows, report["comparisons"]), encoding="utf-8")
    return report


def _read_batch(batch, receipts):
    plan = _read_json(batch / "plan.json")
    resolved = _read_json(batch / "resolved_plan.json")
    saved = _read_json(batch / "batch_result.json")
    yield from _read_experiment(plan, resolved, saved, str(batch), receipts)


def _read_experiment(plan, resolved, saved, batch, receipts):
    if saved["schema_version"] != 1 or plan.get("order", resolved["order"]) != resolved["order"]:
        raise ValueError(f"invalid plan or batch version: {batch}")
    for entry in plan["groups"]:
        name = entry["id"]
        case = {"id": name, "batch": str(batch), "planned_rounds": entry["rounds"], "planned_warmups": entry["warmups"]}
        try:
            result = saved["groups"][name]
            if result["status"] != "passed":
                yield {**case, "status": result["status"], "failure": result.get("failure"), "recorded_rounds": result["rounds"]}
                continue
            planned_order = [index for index, group_id in enumerate(resolved["order"], 1) if group_id == name]
            yield {**case, **_read_successful_run(
                Path(result["directory"]), entry, plan.get("threads", 4), planned_order, result["rounds"],
                receipts, selection=resolved["groups"][name],
            )}
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            yield {**case, "status": "invalid", "reason": str(error)}


def _read_saved_run(directory, receipts):
    if (directory / "run" / "run_result.json").is_file():
        directory = directory / "run"
    results = _read_json(directory / "run_result.json")
    execution = results.get("execution", {})
    rounds = results["warmups"] + results["rounds"]
    entry = {"warmups": len(results["warmups"]), "rounds": len(results["rounds"])}
    sequences = [row["sequence"] for row in rounds]
    if not entry["rounds"] or sequences != sorted(set(sequences)):
        raise ValueError(f"the saved run has an invalid round sequence: {directory}")
    return {
        "id": execution.get("group_id", directory.name), "batch": execution.get("id", str(directory)),
        "planned_rounds": entry["rounds"], "planned_warmups": entry["warmups"],
        **_read_successful_run(directory, entry, results["threads"], sequences, rounds, receipts),
    }


def _read_successful_run(directory, entry, threads, planned_order, recorded, receipts, *, selection=None):
    results = _read_json(directory / "run_result.json")
    if results["schema_version"] != 1 or results["threads"] != threads:
        raise ValueError("the saved round record does not match the execution plan")
    documents = {}
    names = ["config.jsonc", "activation_inputs.json", "circuit_layout.json", "circuit_input.json"]
    for name in names:
        contents = (directory / name).read_bytes()
        if _sha256_bytes(contents) != results["files_sha256"][name]:
            raise ValueError(f"saved run fingerprint mismatch: {name}")
        documents[name] = contents
    config = parse_config(documents["config.jsonc"].decode("utf-8-sig"))
    config_framework = config["framework"]["name"]
    if config_framework == "zktorch_direct_map":
        config_framework = "zktorch"
    if results["keys"]["backend"].startswith("zk-torch-fold-"):
        for name in ("zktorch.onnx", "zktorch-input.json", "params.bin"):
            if _sha256(directory / name) != results["files_sha256"][name]:
                raise ValueError(f"saved run fingerprint mismatch: {name}")
    inputs = json.loads(documents["activation_inputs.json"])
    layout = json.loads(documents["circuit_layout.json"])
    source = {
        "model": inputs["model"], "input_source": inputs["input_source"],
        "token_positions": [token["position"] for token in inputs["tokens"]],
        "positions": layout["input_count"], "config_sha256": results["files_sha256"]["config.jsonc"],
        "activation_inputs_sha256": results["files_sha256"]["activation_inputs.json"],
        "circuit_input_sha256": results["files_sha256"]["circuit_input.json"],
    }
    if selection is not None and (selection["input_sha256"] != source["activation_inputs_sha256"]
        or selection["config_sha256"] != source["config_sha256"]
        or selection["model"] != source["model"] or selection["token_positions"] != source["token_positions"]
        or selection["input_source"] != source["input_source"]
        or results["framework"] != selection["framework"]):
        raise ValueError("the saved source or framework differs from the frozen plan")
    if (config_framework != results["framework"] or layout["framework"] != config_framework
        or layout["capacity"]["k"] != results["k"]
        or layout["capacity"].get("usable_rows") != results["usable_rows"]):
        raise ValueError("the saved framework or capacity differs from the circuit layout")

    _validate_rounds(directory, results, entry, planned_order, recorded)
    settings = config["framework"]
    stem = run_name_stem(config_framework, settings)
    archived_stem = stem.replace("-scale", "_scale")
    if directory.name == "run" and directory.parent.name.startswith(f"{source['model']}-{stem}-"):
        run_name = directory.parent.name
    else:
        run_name = directory.name if directory.name.startswith(f"{archived_stem}-") else archived_stem
    summary = {
        "framework": results["framework"], "source": source, "directory": str(directory),
        "run_name": run_name,
        "quantization": {key: settings[key] for key in _SETTINGS if key in settings},
        "packing": {key: settings[key] for key in _PER_ROW_SETTINGS if key in settings},
        "capacity": layout["capacity"], "tables": {
            key: {name: value for name, value in table.items() if name != "entries"} if isinstance(table, dict) else table
            for key, table in layout["tables"].items()
        },
        "threads": threads, "backend": results["keys"]["backend"], "keys_reused": results["keys_reused"],
        "rounds": results["rounds"], "warmups": results["warmups"],
    }
    if receipts:
        receipt, failure = _match_receipt(directory, source, results, receipts)
        if receipt is None:
            if failure:
                return {**summary, "status": "verification_failed", "reason": failure}
            return {**summary, "status": "unverified", "reason": "缺少這次執行的完整 F20 複驗紀錄"}
        receipt_path, verification = receipt
        summary.update({
            "status": "verified", "verification": str(receipt_path),
            "verification_sha256": _sha256(receipt_path), "independent_rounds": verification["rounds"],
        })
    else:
        summary["status"] = "run_verified"

    summary.update({
        "circuit_statistics": results.get("circuit_statistics") or _read_circuit_statistics(directory, results),
        "metrics": {
            **{key: _metric(results, key) for key in ("genkeys_time", "key_preparation_time", "parameter_load_time") if key in results},
            **{f"median_{metric}": median(_metric(row, metric) for row in results["rounds"]) for metric in _ROUND_METRICS},
            **{f"median_{metric}": median(_metric(row, metric) for row in results["rounds"])
               for metric in ("setup_encode_time", "raw_proof_size") if metric in results["rounds"][0]},
        },
    })
    if "independent_rounds" in summary:
        summary["metrics"]["median_independent_verification_time"] = median(
            _metric(row, "verification_time") for row in summary["independent_rounds"]
        )
    return summary


def _validate_rounds(directory, results, entry, planned, recorded):
    warmups = results["warmups"]
    measured = results["rounds"]
    if len(warmups) != entry["warmups"] or len(measured) != entry["rounds"] or warmups + measured != recorded or [row["sequence"] for row in recorded] != planned:
        raise ValueError("the saved rounds do not match the planned count and order")
    for group, warmup in ((warmups, True), (measured, False)):
        for index, row in enumerate(group, 1):
            if row["verified"] is not True or row["warmup"] is not warmup or row["round"] != index:
                raise ValueError("the saved round is unverified, out of order or mislabeled")
            if row["proof"] != f"proof-{row['sequence']:03}.bin":
                raise ValueError("the saved proof filename does not match the planned sequence")
            proof = directory / row["proof"]
            if _sha256(proof) != row["proof_sha256"] or proof.stat().st_size != row["proof_size"]:
                raise ValueError(f"the saved proof no longer matches its round: {proof.name}")
            for name, digest in row.get("files_sha256", {}).items():
                artifact = Path(name)
                if artifact.parent != Path(f"round-{row['sequence']:03}") or _sha256(directory / artifact) != digest:
                    raise ValueError(f"the saved round artifact changed: {name}")
            for metric in _ROUND_METRICS:
                _metric(row, metric)


def _match_receipt(directory, source, results, receipts):
    recorded = _sha256(directory / "run_result.json")
    expected_rounds = [(row["round"], row["proof"]) for row in results["rounds"]]
    failure = None
    for path, verification in receipts:
        if (verification.get("schema_version") != 1 or verification.get("source") != source
            or verification.get("framework") != results["framework"]
            or verification.get("k") != results["k"]
            or verification.get("params_sha256") != results["keys"]["params_sha256"]
            or verification.get("verification_key_sha256") != results["keys"].get("verification_key_sha256")):
            continue
        try:
            verified_directory = Path(verification["run_directory"])
            if recorded != _sha256(verified_directory / "run_result.json"):
                continue
            if any(_sha256(verified_directory / row["proof"]) != row["proof_sha256"] for row in results["rounds"]):
                continue
        except FileNotFoundError:
            continue
        rounds = verification["rounds"]
        if [(row["round"], row["proof"]) for row in rounds] != expected_rounds:
            continue
        if verification.get("passed") is True and all(row["verified"] is True for row in rounds):
            return (path, verification), None
        reasons = [row.get("reason", "複驗失敗") for row in rounds if row["verified"] is not True]
        failure = "；".join(reasons) or verification.get("reason", "複驗失敗")
    return None, failure


def _read_circuit_statistics(directory, results):
    check = subprocess.run(
        ["cargo", "run", "--locked", "--release", "--quiet", "--manifest-path", str(_CARGO_MANIFEST),
         "--bin", "halo2_keys", "--", "capacity", results["framework"], str(directory / "circuit_input.json")],
        capture_output=True, text=True,
    )
    if check.returncode:
        raise ValueError("could not inspect the saved Halo2 circuit configuration")
    capacity = json.loads(check.stdout)
    if (capacity["k"], capacity["usable_rows"]) != (results["k"], results["usable_rows"]):
        raise ValueError("the inspected circuit capacity differs from the saved run")
    return capacity["circuit_statistics"]


def _compare_groups(groups):
    comparable = {}
    for group in groups:
        if group["status"] in _VERIFIED_STATUSES:
            scope = (group["batch"], group["source"]["activation_inputs_sha256"], group["source"]["positions"],
                     group["backend"], group["threads"], group["planned_warmups"], group["planned_rounds"])
            comparable.setdefault(scope, []).append(group)
    comparisons = []
    for candidates in comparable.values():
        baseline, *others = candidates
        for candidate in others:
            reference = baseline["metrics"]["median_proving_time"]
            change = candidate["metrics"]["median_proving_time"] - reference
            comparisons.append({
                "batch": baseline["batch"], "baseline": baseline["id"], "candidate": candidate["id"],
                "baseline_run": baseline["run_name"], "candidate_run": candidate["run_name"],
                "proving_time_change_seconds": change,
                "proving_time_change_percent": 100 * change / reference if reference else None,
                "proof_size_change_bytes": candidate["metrics"]["median_proof_size"] - baseline["metrics"]["median_proof_size"],
            })
    return comparisons


def _report_rows(report):
    rows = []
    for group in report["groups"]:
        source = group.get("source", {})
        scale = group.get("quantization", {})
        capacity = group.get("capacity", {})
        tables = group.get("tables", {})
        packing = group.get("packing", {})
        columns = group.get("circuit_statistics", {})
        metrics = group.get("metrics", {})
        rows.append({
            "experiment.run_name": group.get("run_name") or group["id"],
            "experiment.model": source.get("model"),
            "experiment.framework": group.get("framework"),
            "experiment.token_count": len(source["token_positions"]) if source else None,
            "experiment.input_count": source.get("positions"),
            "experiment.run_directory": group.get("directory"),
            "scale.input": scale.get("input_scale"),
            "scale.output": scale.get("output_scale"),
            "scale.coefficient": scale.get("coefficient_scale"),
            "scale.interval": scale.get("interval"),
            "scale.input_range": scale.get("input_range"),
            **{f"per_row.{key}": packing.get(key) for key in _PER_ROW_SETTINGS},
            "layout.domain_rows": capacity.get("selected_rows"),
            "layout.conversion_tables_rows": tables.get("conversion", {}).get("rows"),
            "layout.coefficient_lookup_tables_rows": tables.get("hermite_lookup", {}).get("rows"),
            "layout.direct_map_rows": tables.get("direct_map", {}).get("rows", capacity.get("native_lookup_rows")),
            "layout.public_io_rows": tables.get("public_io", {}).get("rows"),
            "layout.advice_columns": columns.get("advice_columns"),
            "layout.fixed_columns": columns.get("fixed_columns"),
            "layout.instance_columns": columns.get("instance_columns"),
            "layout.lookup_arguments": columns.get("lookup_arguments"),
            "timing.threads": group.get("threads"),
            "timing.warmup_rounds": group["planned_warmups"],
            "timing.measured_rounds": group["planned_rounds"],
            "timing.prove_median_s": metrics.get("median_proving_time"),
            "timing.verify_median_s": metrics.get("median_verification_time"),
            "timing.independent_verify_median_s": metrics.get("median_independent_verification_time"),
            "timing.keygen_s": metrics.get("genkeys_time"),
            "timing.setup_encode_median_s": metrics.get("median_setup_encode_time"),
            "timing.key_preparation_s": metrics.get("key_preparation_time"),
            "timing.parameter_load_s": metrics.get("parameter_load_time"),
            "proof.size_bytes": metrics.get("median_proof_size"),
            "verification.status": group["status"],
            "verification.reason": group.get("reason") or (group.get("failure") or {}).get("reason"),
        })

    return rows


def _csv_header(key):
    labels = {
        "scale.input": "input_scale",
        "scale.output": "output_scale",
        "scale.coefficient": "coefficient_scale",
        "proof.size_bytes": "proof_size_bytes",
        "verification.status": "verification_status",
        "verification.reason": "failure_reason",
    }
    return labels.get(key, key.split(".", 1)[1])


def _spreadsheet_columns(rows):
    return [key for key in rows[0] if key != "timing.setup_encode_median_s"]


def _write_csv(path, rows):
    columns = _spreadsheet_columns(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([_csv_header(key) for key in columns])
        writer.writerows([row[key] for key in columns] for row in rows)


def _excel_column(index):
    letters = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def _excel_text_width(value):
    return max(
        (sum(2 if east_asian_width(char) in ("F", "W") else 1 for char in line)
         for line in str(value).splitlines()),
        default=0,
    )


def _write_xlsx(path, rows):
    columns = _spreadsheet_columns(rows)
    values = [[_csv_header(key) for key in columns], *[[row[key] for key in columns] for row in rows]]
    text_widths = [[_excel_text_width(value) if value is not None else 0 for value in row] for row in values]
    widths = [min(220, max(12, math.ceil(max(column) * 1.15) + 4)) for column in zip(*text_widths)]

    with ZipFile(_EXCEL_TEMPLATE) as template:
        sheet = ET.fromstring(template.read(_EXCEL_SHEET))
        data = sheet.find(f"{_EXCEL_NS}sheetData")
        # The two template rows hold the header and body styles for each group.
        styles = [
            dict(zip(_EXCEL_GROUPS, (cell.attrib["s"] for cell in row), strict=True))
            for row in data
        ]
        data.clear()
        dimensions = ET.Element(f"{_EXCEL_NS}cols")
        sheet.insert(list(sheet).index(data), dimensions)
        for index, width in enumerate(widths, 1):
            ET.SubElement(dimensions, f"{_EXCEL_NS}col", {
                "min": str(index), "max": str(index), "width": str(width), "customWidth": "1",
            })
        for number, (values_row, text_row) in enumerate(zip(values, text_widths, strict=True), 1):
            lines = max(
                max(len(str(value).splitlines()), math.ceil(size * 1.15 / (width - 3)))
                for value, size, width in zip(values_row, text_row, widths, strict=True)
            )
            row = ET.SubElement(data, f"{_EXCEL_NS}row", {
                "r": str(number), "ht": str(min(409, 16 * max(1, lines))), "customHeight": "1",
            })
            row_styles = styles[0 if number == 1 else 1]
            for index, (key, value) in enumerate(zip(columns, values_row, strict=True), 1):
                cell = ET.SubElement(row, f"{_EXCEL_NS}c", {
                    "r": f"{_excel_column(index)}{number}", "s": row_styles[key.split(".", 1)[0]],
                })
                if isinstance(value, (int, float)):
                    ET.SubElement(cell, f"{_EXCEL_NS}v").text = str(value)
                elif value is not None:
                    cell.set("t", "inlineStr")
                    inline = ET.SubElement(cell, f"{_EXCEL_NS}is")
                    ET.SubElement(inline, f"{_EXCEL_NS}t", {"xml:space": "preserve"}).text = str(value).translate(_EXCEL_TEXT_CLEANUP)

        with ZipFile(path, "x", compression=ZIP_DEFLATED) as workbook:
            for name in template.namelist():
                content = ET.tostring(sheet, encoding="utf-8", xml_declaration=True) if name == _EXCEL_SHEET else template.read(name)
                workbook.writestr(name, content)


def _settings_table(rows):
    current = [row for row in rows if row["experiment.framework"] is not None]
    if len(current) < 2:
        return None

    labels = {
        "experiment.model": "模型", "experiment.framework": "框架", "experiment.token_count": "Token 數",
        "scale.input": "輸入刻度", "scale.output": "輸出刻度", "scale.coefficient": "係數刻度",
        "scale.interval": "Interval", "scale.input_range": "輸入範圍",
        "layout.domain_rows": "Halo2 列數", "layout.direct_map_rows": "直接查表列數",
        "timing.threads": "執行緒", "timing.warmup_rounds": "暖機輪數", "timing.measured_rounds": "正式輪數",
    }
    differences = []
    for key in current[0]:
        if key in labels or key.startswith(("scale.", "per_row.")):
            values = [row[key] for row in current if row[key] is not None]
            if values and any(value != values[0] for value in values[1:]):
                differences.append((key, labels.get(key, _csv_header(key))))

    if differences:
        columns = [("experiment.run_name", "實驗名稱"), *differences]
        return _markdown_table("設定差異", columns, current)
    return None


def _summary(rows, comparisons):
    status = {
        "run_verified": "執行時驗證", "verified": "獨立複驗",
        "failed": "執行失敗", "invalid": "紀錄無效", "unverified": "待複驗", "verification_failed": "複驗失敗",
    }
    results = (
        ("experiment.run_name", "實驗名稱"), ("experiment.model", "模型"),
        ("timing.prove_median_s", "產證中位數（秒）"), ("timing.verify_median_s", "驗證中位數（秒）"),
        ("proof.size_bytes", "證明大小（位元組）"), ("verification.status", "驗證結果"),
    )
    if any(row["verification.reason"] for row in rows):
        results += (("verification.reason", "原因"),)
    display_rows = [
        {
            **row,
            "verification.status": status.get(row["verification.status"], row["verification.status"]),
        }
        for row in rows
    ]
    settings = _settings_table(rows)
    tables = [settings] if settings is not None else []
    tables.append(_markdown_table("結果表", results, display_rows))
    if comparisons:
        summary = (
            ("baseline_run", "基準實驗"), ("candidate_run", "比較實驗"),
            ("proving_time_change_percent", "產證中位數變化（%）"),
        )
        tables.append(_markdown_table("數據摘要", summary, comparisons))
    return "\n\n".join(tables) + "\n"


def _markdown_table(title, columns, rows):
    def row_line(values):
        return "| " + " | ".join(values) + " |"

    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.6f}".rstrip("0").rstrip(".") or "0"
        return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")

    header = row_line(label for _, label in columns)
    separators = row_line("---" for _ in columns)
    body = [row_line(cell(row.get(key)) for key, _ in columns) for row in rows]
    return "\n".join([f"## {title}", "", header, separators, *body])


def _metric(row, name):
    value = row[name]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid measurement: {name}")
    return value


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _sha256_bytes(contents):
    return hashlib.sha256(contents).hexdigest()


def _read_json(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description="Build a comparison from saved experiment rounds.")
    parser.add_argument("--batch", action="append", default=[], type=Path, help="Read an archived batch directory.")
    parser.add_argument("--run", action="append", default=[], type=Path, help="Read a saved experiment or its run directory.")
    parser.add_argument("--verification", action="append", default=[], type=Path)
    parser.add_argument("--no-comparisons", action="store_true", help="Omit performance comparisons for acceptance runs.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.batch and not args.run:
        parser.error("provide at least one --run or archived --batch")
    report = report_results(
        args.batch, args.verification, args.output, runs=args.run,
        compare_measurements=not args.no_comparisons,
    )
    print(json.dumps({"output": str(args.output), "verified_groups": sum(group["status"] in _VERIFIED_STATUSES for group in report["groups"]),
                      "comparisons": len(report["comparisons"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
