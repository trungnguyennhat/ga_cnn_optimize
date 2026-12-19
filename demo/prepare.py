"""Export archived experiments for file:// playback. Python standard library only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results" / "hardware_aware"
RUNS = {
    "NSGA-II": ("ga_search", "ga", 5),
    "Random": ("random_search", "random", 7),
    "MOEA/D": ("moead_search", "moead", 10),
    "SPEA2": ("spea2_search/spea2_batch64", "spea2_batch64", 8),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def costs(arch):
    """Count conv/linear MACs and trainable parameters, including BN and FC bias."""
    cin = arch["stage_channels"][0]
    params, macs = 29 * cin, 27 * cin * 64**2
    stages = zip(arch["stage_blocks"], arch["stage_channels"], arch["kernel_sizes"])
    for i, (blocks, cout, k) in enumerate(stages):
        weights = (cin + (2 * blocks - 1) * cout) * cout * k**2
        params += 4 * blocks * cout
        if i:
            weights += cin * cout
            params += 2 * cout
        params += weights
        macs += weights * (64 >> i)**2
        cin = cout
    return params + cin * 7 + 7, macs + cin * 7


BOUNDS = [costs(dict(stage_channels=[c, 2*c, 4*c, 8*c], stage_blocks=[b]*4,
                     kernel_sizes=[k]*4)) for c, b, k in [(16, 1, 3), (64, 3, 5)]]


def hypervolume(front):
    # Same search-space normalization and origin as src/hardware_analysis.py.
    (p0, m0), (p1, m1) = BOUNDS
    boxes = [(x["auc"], (p1-x["p"])/(p1-p0), (m1-x["m"])/(m1-m0)) for x in front]
    total = prev = 0
    for a in sorted({v[0] for v in boxes}):
        height = 0
        for w, h in sorted(((w, h) for u, w, h in boxes if u >= a), reverse=True):
            total += (a-prev) * w * max(0, h-height)
            height = max(height, h)
        prev = a
    return total


def dominates(x, y):
    return (x["auc"] >= y["auc"] and x["p"] <= y["p"] and x["m"] <= y["m"]
            and any(x[k] != y[k] for k in ("auc", "p", "m")))


def key(row):
    return json.dumps(row["architecture"], sort_keys=True)


def export(name, search, test, count):
    data = read(ROOT / search / "seed_42/summary.json")
    cfg = data["config"]
    require((cfg["seed"], cfg["batch_size"], cfg["epochs"], len(data["evaluated"]))
            == (42, 64, 20, 60), search)
    rows, front = [], []
    for n, item in enumerate(data["evaluated"], 1):
        x = dict(n=n, auc=item["val_macro_auc_ovr"], p=item["parameter_count"],
                 m=item["macs"], architecture=item["architecture"])
        require(item["evaluation"] == n and costs(x["architecture"]) == (x["p"], x["m"]), (name, n))
        rows.append(x)
        if not any(dominates(y, x) for y in front):
            front = [y for y in front if not dominates(x, y)] + [x]
        x.update(front=[y["n"] for y in front], hv=hypervolume(front),
                 best=max(y["auc"] for y in rows))
        require(x["best"] == item["best_auc_so_far"] and len(front) == item["pareto_size_so_far"],
                (name, n, "prefix mismatch"))

    pending = {key(y): y for y in front}
    require(len(front) == len(pending) == count and
            set(pending) == {key(y) for y in data["pareto_front"]}, name)
    folder = ROOT / "test_eval/seed_42" / test
    for summary in read(folder / "summary.json")["results"]:
        model = summary["model"]
        r = read(folder / model / "seed_42/result.json")
        y = pending.pop(key(r))
        require(r["model"] == model and r["selection"]["rule"] == "pareto_front"
                and r["selection"]["search_val_macro_auc_ovr"] == y["auc"]
                and (r["parameter_count"], r["macs"]) == (y["p"], y["m"])
                and (r["config"]["seed"], r["config"]["epochs"]) == (42, 60), model)
        y["test"] = dict(r["test_metrics"], epoch=r["best_epoch"],
                         val=r["validation_metrics"]["val_macro_auc_ovr"], model=model)
    require(not pending, (name, pending.keys()))
    print(name, len(rows), len(front), max(x["test"]["test_macro_auc_ovr"] for x in front))
    return dict(name=name, rows=rows)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    from demo.lineage import replay

    runs = [export(name, *args) for name, args in RUNS.items()]
    for run in runs:
        search = RUNS[run["name"]][0]
        replay(run, read(ROOT / search / "seed_42/summary.json")["config"])
    payload = json.dumps(runs, allow_nan=False, separators=(",", ":"))
    (HERE / "replay.js").write_text("const runs = " + payload + ";\n", encoding="utf-8")
