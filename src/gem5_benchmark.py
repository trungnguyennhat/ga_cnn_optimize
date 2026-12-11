"""Export and benchmark the 11 saved hardware-aware Pareto checkpoints."""

import argparse
import csv
import json
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTS = ROOT / "results/hardware_aware/test_eval_all_fronts"
OUTPUT = FRONTS / "gem5_pi5"
TOOLS = ROOT / "tools/gem5"


def front_entries():
    report = (ROOT / "results/pareto_front_test_eval.md").read_text(encoding="utf-8")
    section = report.split("## Pareto front theo kết quả test hardware-aware\n", 1)[1].split("\n## ", 1)[0]
    entries = re.findall(
        r"\(hardware_aware/test_eval/seed_42/(\w+)/\w+_pareto_([a-f0-9]{64})/seed_42/result\.json\)",
        section,
    )
    if len(entries) != 11 or len(set(entries)) != 11:
        raise ValueError("Expected 11 distinct entries in the hardware-aware test Pareto table")
    return entries


def export(entries, index):
    import torch

    from src.model import build_model
    from src.test_eval import load_test_data
    from src.train import DATA_PATH

    torch.set_num_threads(1)
    data = load_test_data(DATA_PATH)
    if not 0 <= index < len(data):
        raise ValueError(f"Test input index must be between 0 and {len(data) - 1}")
    image, label = data[index]
    image = image.unsqueeze(0).contiguous()
    output = OUTPUT / "export" / str(index)
    output.mkdir(parents=True, exist_ok=True)
    image.numpy().astype("<f4").tofile(output / "input.bin")
    for method, arch_hash in entries:
        source = FRONTS / method / arch_hash
        result = json.loads((source / "result.json").read_text(encoding="utf-8"))
        # Local training checkpoints may contain NumPy objects in their metadata.
        checkpoint = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
        architecture = result["architecture"]
        if architecture != checkpoint["architecture"]:
            raise ValueError(f"Checkpoint and test result disagree in {source}")
        model = build_model(architecture).eval()
        model.load_state_dict(checkpoint["state_dict"])
        target = output / method / arch_hash
        target.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            logits = model(image)
            traced = torch.jit.trace(model, image)
            torch.testing.assert_close(logits, traced(image))
            traced.save(str(target / "model.pt"))
        metadata = {"test_index": index, "label": label.item(), "logits": logits[0].tolist()}
        (target / "reference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Exported {method}/{arch_hash}", flush=True)


def benchmark(entries, args):
    export_dir = OUTPUT / "export" / str(args.input_index)
    run_dir = OUTPUT / args.cpu / str(args.input_index)

    def run_model(entry):
        method, arch_hash = entry
        model = export_dir / method / arch_hash
        target = run_dir / method / arch_hash
        target.mkdir(parents=True, exist_ok=True)
        expected = json.loads((model / "reference.json").read_text(encoding="utf-8"))
        checkpoint_result = json.loads((FRONTS / method / arch_hash / "result.json").read_text(encoding="utf-8"))
        with (target / "conversion.log").open("w") as log:
            subprocess.run([
                args.pnnx, "model.pt", "inputshape=[1,3,64,64]", "fp16=0",
            ], cwd=model, stdout=log, stderr=subprocess.STDOUT, check=True)

        param = model / "model.ncnn.param"
        layers = [line.split() for line in param.read_text().splitlines()[2:] if line.strip()]
        inputs = [layer[4] for layer in layers if layer[0] == "Input"]
        consumed = {blob for layer in layers for blob in layer[4:4 + int(layer[2])]}
        outputs = [
            blob for layer in layers
            for blob in layer[4 + int(layer[2]):4 + int(layer[2]) + int(layer[3])]
            if blob not in consumed
        ]
        input_blob, = inputs
        output_blob, = outputs
        print(f"Running {args.cpu}: {method}/{arch_hash[:12]}", flush=True)
        with (target / "simulator.log").open("w") as log:
            subprocess.run([
                str(args.gem5.resolve()), "--outdir=" + str(target), str(TOOLS / "pi5_se.py"),
                "--cpu", args.cpu, str(args.binary.resolve()), str(param), str(model / "model.ncnn.bin"),
                str(export_dir / "input.bin"), input_blob, output_blob,
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
        log_lines = (target / "simulator.log").read_text(errors="replace").splitlines()
        logits_line, = [line for line in log_lines if line.startswith("BENCHMARK_LOGITS ")]
        logits = [float(value) for value in logits_line.split()[1:]]
        if len(logits) != 7 or not all(
            math.isclose(a, b, rel_tol=2e-3, abs_tol=2e-3) for a, b in zip(logits, expected["logits"])
        ):
            raise ValueError(f"ncnn logits differ from PyTorch in {target}")
        blocks = (target / "stats.txt").read_text().split("Begin Simulation Statistics")
        stats = dict(re.findall(r"(?m)^([\w.]+)\s+(\d+)\s", blocks[1]))
        ticks, tick_freq = int(stats["simTicks"]), int(stats["simFreq"])
        if ticks <= 0 or tick_freq <= 0:
            raise ValueError(f"Invalid inference statistics in {target}")
        latency = ticks / tick_freq
        metrics = checkpoint_result["test_metrics"]
        row = {
            "method": method, "architecture_sha256": arch_hash, "cpu": args.cpu,
            "test_index": args.input_index, "sim_ticks": ticks, "sim_freq": tick_freq,
            "sim_instructions": int(stats["simInsts"]), "inference_ms": 1000 * latency,
            "test_macro_auc_ovr": metrics["test_macro_auc_ovr"],
            "parameters": checkpoint_result["parameter_count"],
            "macs": checkpoint_result["macs"],
        }
        (target / "benchmark.json").write_text(json.dumps({**row, "logits": logits}, indent=2), encoding="utf-8")
        print(f"Completed {method}/{arch_hash[:12]}: {row['inference_ms']:.3f} simulated ms", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run_model, entries))
    name = "summary.csv" if args.limit is None else f"smoke_{args.limit}.csv"
    with (run_dir / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    export_cmd = subparsers.add_parser("export")
    run_cmd = subparsers.add_parser("run")
    for cmd in (export_cmd, run_cmd):
        cmd.add_argument("--input-index", type=int, default=0)
    run_cmd.add_argument("--cpu", choices=("atomic", "timing", "o3"), default="o3")
    run_cmd.add_argument("--limit", type=int, choices=range(1, 12))
    run_cmd.add_argument("--jobs", type=int, choices=range(1, 12), default=3)
    run_cmd.add_argument("--gem5", type=Path, required=True)
    run_cmd.add_argument("--binary", type=Path, required=True)
    run_cmd.add_argument("--pnnx", default="pnnx")
    args = parser.parse_args()
    entries = front_entries()
    if args.action == "export":
        export(entries, args.input_index)
    else:
        def macs(entry):
            method, arch_hash = entry
            result = FRONTS / method / arch_hash / "result.json"
            return json.loads(result.read_text(encoding="utf-8"))["macs"]

        selected = sorted(entries, key=macs)[:args.limit]
        benchmark(selected if args.limit is not None else selected[::-1], args)


if __name__ == "__main__":
    main()
