"""Replay the fixed seed-42 runs using archived fitness only. No model imports."""
import math
import random

from src.ga_search.nsga2 import (
    HARDWARE_DIRECTIONS,
    Individual,
    crowding_distance,
    dominates,
    nondominated_sort,
    select_survivors,
)
from src.moead_search.moead import _objectives, _reference_weights
from src.search_space import (
    canonical_architecture,
    mutate_architecture,
    random_architecture,
    uniform_crossover,
)
from src.spea2_search.spea2 import select_archive


def r5(v):
    return round(float(v), 5)


class GenePicker:
    """Record which parent was drawn even if both alleles have the same value."""

    def __init__(self, rng):
        self.rng = rng
        self.mask = []

    def choice(self, pair):
        index = self.rng.choice((0, 1))
        self.mask.append(index)
        return pair[index]


def breed(pair, rng, cfg, **selection):
    a, b = pair
    picker = GenePicker(rng)
    cross = rng.random() < cfg.get("crossover_rate", 0.8)
    before = uniform_crossover(a.architecture, b.architecture, picker) if cross else a.architecture
    child = mutate_architecture(before, rng, cfg.get("mutation_probability", 0.15))
    return child, dict(parents=[a.n, b.n], mask=picker.mask, **selection)


def tournament(pop, rng, cfg, spea):
    pair, rounds = [], []
    for _ in range(2):
        if spea:
            draw = rng.choices(pop, k=cfg["tournament_size"])
            winner = min(draw, key=lambda x: x[1])[0]
            rounds.append([dict(n=x.n, fitness=r5(f)) for x, f in draw])
        else:
            draw = rng.sample(pop, cfg["tournament_size"])
            winner = min(draw, key=lambda x: (x.rank, -x.crowding))
            rounds.append([
                dict(n=x.n, rank=x.rank,
                     crowd=r5(x.crowding) if math.isfinite(x.crowding) else None)
                for x in draw
            ])
        pair.append(winner)
    return breed(pair, rng, cfg, rounds=rounds)


def trace_nsga2_generation(g, parents_pop, offspring, size, rows):
    """Compute exact NSGA-II sorting, crowding distance components, and survival for generation g."""
    combined = parents_pop + offspring
    parent_ids = {x.n for x in parents_pop}
    dom_by = {x.n: [] for x in combined}
    dom_out = {x.n: 0 for x in combined}
    for i, a in enumerate(combined):
        for j in range(i + 1, len(combined)):
            b = combined[j]
            if dominates(a.fitness, b.fitness, HARDWARE_DIRECTIONS):
                dom_by[b.n].append(a.n)
                dom_out[a.n] += 1
            elif dominates(b.fitness, a.fitness, HARDWARE_DIRECTIONS):
                dom_by[a.n].append(b.n)
                dom_out[b.n] += 1

    fronts = nondominated_sort(combined, HARDWARE_DIRECTIONS)
    cd_parts_map = {}
    front_summaries = []
    survivors_check = []

    for r_idx, front in enumerate(fronts):
        crowding_distance(front)
        parts = {x.n: [0.0, 0.0, 0.0] for x in front}
        spans = []
        if len(front) <= 2:
            for x in front:
                parts[x.n] = [None, None, None]
            for obj in range(3):
                vals = [x.fitness[obj] for x in front]
                spans.append(r5(max(vals) - min(vals)) if obj == 0 else max(vals) - min(vals))
        else:
            for obj in range(3):
                ordered = sorted(front, key=lambda item: item.fitness[obj])
                span = ordered[-1].fitness[obj] - ordered[0].fitness[obj]
                spans.append(r5(span) if obj == 0 else span)
                if span == 0:
                    continue
                parts[ordered[0].n][obj] = None
                parts[ordered[-1].n][obj] = None
                for k in range(1, len(ordered) - 1):
                    contrib = (ordered[k + 1].fitness[obj] - ordered[k - 1].fitness[obj]) / span
                    parts[ordered[k].n][obj] = r5(contrib)
        cd_parts_map.update(parts)

        remaining = size - len(survivors_check)
        ordered_front = sorted(front, key=lambda item: item.crowding, reverse=True)
        taken = ordered_front[:max(0, remaining)]
        is_split = 0 < remaining < len(front)
        survivors_check.extend(taken)
        front_summaries.append(dict(
            rank=r_idx,
            members=[x.n for x in ordered_front],
            spans=spans,
            split=is_split,
            taken=len(taken),
        ))

    survivors = select_survivors(combined, size, HARDWARE_DIRECTIONS)
    if [x.n for x in survivors] != [x.n for x in survivors_check]:
        raise ValueError(f"NSGA-II gen {g} survivor trace mismatch")

    kept_ids = {x.n for x in survivors}
    entries = []
    for front in fronts:
        for x in sorted(front, key=lambda item: item.crowding, reverse=True):
            src = "init" if g == 0 else ("parent" if x.n in parent_ids else "child")
            entries.append(dict(
                n=x.n,
                src=src,
                domCount=len(dom_by[x.n]),
                domBy=dom_by[x.n],
                dominates=dom_out[x.n],
                rank=x.rank,
                cd=r5(x.crowding) if math.isfinite(x.crowding) else None,
                cdParts=cd_parts_map[x.n],
                kept=x.n in kept_ids,
            ))

    start_n, end_n = offspring[0].n, offspring[-1].n
    hv_before = rows[start_n - 2]["hv"] if start_n > 1 else 0.0
    hv_after = rows[end_n - 1]["hv"]
    trace = dict(
        g=g,
        range=[start_n, end_n],
        parents_pop=[x.n for x in parents_pop],
        offspring=[x.n for x in offspring],
        combined=entries,
        fronts=front_summaries,
        survivors=[x.n for x in survivors],
        hv_before=r5(hv_before),
        hv_after=r5(hv_after),
    )
    return survivors, trace


def trace_spea2_generation(g, archive_prev, offspring, capacity, rows):
    """Compute exact SPEA2 strength, raw fitness, k-th distance density, and archive selection."""
    prev_inds = [x for x, _ in archive_prev]
    prev_ids = {x.n for x in prev_inds}
    # Match exact order in run_spea2: population + [item for item, _ in archive]
    candidates = offspring + prev_inds
    objectives = [item.fitness for item in candidates]
    size = len(candidates)

    dominated = [
        [j for j, right in enumerate(objectives) if dominates(left, right, HARDWARE_DIRECTIONS)]
        for left in objectives
    ]
    strength = [len(losers) for losers in dominated]
    raw_fitness = [0] * size
    for losers in dominated:
        for j in losers:
            raw_fitness[j] += len(losers)

    columns = list(zip(*objectives))
    minima = [min(col) for col in columns]
    maxima = [max(col) for col in columns]
    spans = [hi - lo for hi, lo in zip(maxima, minima)]
    points = [
        [(value - lo) / span if span else 0.0 for value, lo, span in zip(row, minima, spans)]
        for row in objectives
    ]
    distances = [[math.dist(left, right) for right in points] for left in points]
    k_idx = min(math.isqrt(size), size - 1)
    kdists, densities, scores = [], [], []
    for i, raw in enumerate(raw_fitness):
        neighbors = sorted(distance for j, distance in enumerate(distances[i]) if j != i)
        kd = neighbors[k_idx - 1] if neighbors else 0.0
        dens = 1.0 / (kd + 2.0) if neighbors else 0.0
        kdists.append(kd)
        densities.append(dens)
        scores.append(raw + dens)

    nd_indices = [i for i, raw in enumerate(raw_fitness) if raw == 0]
    nd_count = len(nd_indices)
    kept = list(nd_indices)
    status = {}
    trunc_order = {}

    if len(kept) < capacity:
        mode = "fill"
        for i in kept:
            status[i] = "nd_kept"
        ranked = sorted((i for i, raw in enumerate(raw_fitness) if raw > 0), key=scores.__getitem__)
        fill = ranked[:capacity - len(kept)]
        kept.extend(fill)
        for i in fill:
            status[i] = "dom_fill"
        for i in ranked[capacity - len(nd_indices):]:
            status[i] = "dropped"
    elif len(kept) > capacity:
        mode = "truncate"
        step_rm = 0
        while len(kept) > capacity:
            closest = min(kept, key=lambda i: sorted(distances[i][j] for j in kept if j != i))
            kept.remove(closest)
            step_rm += 1
            status[closest] = "truncated"
            trunc_order[closest] = step_rm
        for i in kept:
            status[i] = "nd_kept"
        for i in range(size):
            if i not in status:
                status[i] = "dropped"
    else:
        mode = "exact"
        for i in kept:
            status[i] = "nd_kept"
        for i in range(size):
            if i not in status:
                status[i] = "dropped"

    archive_next = select_archive(candidates, capacity)
    if [x.n for x, _ in archive_next] != [candidates[i].n for i in kept]:
        raise ValueError(f"SPEA2 gen {g} archive trace mismatch")

    priority = {"nd_kept": 0, "dom_fill": 1, "truncated": 2, "dropped": 3}
    entries = []
    for i in sorted(range(size), key=lambda idx: (priority[status[idx]], scores[idx])):
        x = candidates[i]
        src = "init" if g == 0 else ("archive" if x.n in prev_ids else "child")
        entries.append(dict(
            n=x.n,
            src=src,
            strength=strength[i],
            raw=raw_fitness[i],
            kdist=r5(kdists[i]),
            density=r5(densities[i]),
            fitness=r5(scores[i]),
            status=status[i],
            truncOrder=trunc_order.get(i),
        ))

    start_n, end_n = offspring[0].n, offspring[-1].n
    hv_before = rows[start_n - 2]["hv"] if start_n > 1 else 0.0
    hv_after = rows[end_n - 1]["hv"]
    trace = dict(
        g=g,
        range=[start_n, end_n],
        archive_prev=[x.n for x in prev_inds],
        offspring=[x.n for x in offspring],
        k=k_idx,
        bounds=[[r5(minima[0]), r5(maxima[0])], [minima[1], maxima[1]], [minima[2], maxima[2]]],
        nd_count=nd_count,
        selection_mode=mode,
        candidates=entries,
        archive_next=[x.n for x, _ in archive_next],
        hv_before=r5(hv_before),
        hv_after=r5(hv_after),
    )
    return archive_next, trace


def replay(run, cfg):
    name = run["name"]
    rows = run["rows"]
    if name == "Random":
        generations = []
        for g in range(6):
            start_idx = g * 10
            batch = rows[start_idx:start_idx + 10]
            prev_front = set(rows[start_idx - 1]["front"]) if start_idx > 0 else set()
            end_front = set(batch[-1]["front"])
            batch_ids = {x["n"] for x in batch}
            generations.append(dict(
                g=g,
                range=[batch[0]["n"], batch[-1]["n"]],
                samples=[x["n"] for x in batch],
                best_before=r5(rows[start_idx - 1]["best"]) if start_idx > 0 else None,
                best_after=r5(batch[-1]["best"]),
                pareto_added=sorted(end_front & batch_ids),
                pareto_removed=sorted(prev_front - end_front),
                pareto_end=sorted(end_front),
                hv_before=r5(rows[start_idx - 1]["hv"]) if start_idx > 0 else 0.0,
                hv_after=r5(batch[-1]["hv"]),
            ))
        run["generations"] = generations
        return

    rng = random.Random(cfg["seed"])
    size = cfg["population_size"]
    seen, history = set(), []

    def accept(child, info=None):
        row = rows[len(history)]
        if child != row["architecture"]:
            raise ValueError(f"{name} #{row['n']}: seed replay mismatch")
        if info:
            row["family"] = info
        x = Individual(child, (row["auc"], row["p"], row["m"]))
        x.n = row["n"]
        history.append(x)
        seen.add(canonical_architecture(child))
        return x

    def unique(make):
        for attempt in range(50 if name == "MOEA/D" else 100):
            child, info = make()
            if canonical_architecture(child) not in seen:
                return accept(child, dict(info, skipped=attempt))
        raise ValueError(f"{name}: unexpected fallback to random sampling")

    while len(history) < size:
        child = random_architecture(rng)
        if canonical_architecture(child) not in seen:
            accept(child)

    generations = []

    if name == "MOEA/D":
        pop = history.copy()
        weights = _reference_weights(size)
        neighborhoods = [
            sorted(range(size), key=lambda j: math.dist(weights[i], weights[j]))[:cfg["neighborhood_size"]]
            for i in range(size)
        ]
        run["weights"] = [[round(w, 4) for w in weight] for weight in weights]
        run["neighborhoods"] = [[j + 1 for j in nb] for nb in neighborhoods]

        def compute_bounds(hist):
            return [(min(col), max(col)) for col in zip(*map(_objectives, hist))]

        def tcheby(x, weight, bounds):
            return max(
                max(w, 1e-6) * (v - lo) / (hi - lo or 1)
                for v, w, (lo, hi) in zip(_objectives(x), weight, bounds)
            )

        bounds0 = compute_bounds(history)
        generations.append(dict(
            g=0,
            range=[1, size],
            order=list(range(1, size + 1)),
            ideal=[r5(bounds0[0][0]), bounds0[1][0], bounds0[2][0]],
            upper=[r5(bounds0[0][1]), bounds0[1][1], bounds0[2][1]],
            updates=[],
            slots=[
                dict(slot=j + 1, n=pop[j].n, prev_n=None, score=r5(tcheby(pop[j], weights[j], bounds0)))
                for j in range(size)
            ],
            hv_before=0.0,
            hv_after=r5(rows[size - 1]["hv"]),
        ))

        g = 0
        while len(history) < len(rows):
            g += 1
            prev_slots = [x.n for x in pop]
            order = rng.sample(range(size), size)
            updates = []
            start_n = len(history) + 1
            for i in order:
                slots = neighborhoods[i]
                neighbors = [pop[j] for j in slots]
                child = unique(lambda: breed(rng.choices(neighbors, k=2), rng, cfg,
                                             pool=[x.n for x in neighbors], subproblem=i + 1))
                bounds = compute_bounds(history)
                checks = []
                replaced = 0
                for j in rng.sample(slots, len(slots)):
                    old_s = tcheby(pop[j], weights[j], bounds)
                    new_s = tcheby(child, weights[j], bounds)
                    did_replace = new_s < old_s
                    checks.append(dict(
                        slot=j + 1,
                        old_n=pop[j].n,
                        old_score=r5(old_s),
                        new_score=r5(new_s),
                        replaced=did_replace,
                    ))
                    if did_replace:
                        pop[j] = child
                        replaced += 1
                        if replaced == 2:
                            break
                updates.append(dict(
                    n=child.n,
                    subproblem=i + 1,
                    parents=rows[child.n - 1]["family"]["parents"],
                    checks=checks,
                ))
            end_n = len(history)
            bounds_end = compute_bounds(history)
            generations.append(dict(
                g=g,
                range=[start_n, end_n],
                order=[i + 1 for i in order],
                ideal=[r5(bounds_end[0][0]), bounds_end[1][0], bounds_end[2][0]],
                upper=[r5(bounds_end[0][1]), bounds_end[1][1], bounds_end[2][1]],
                updates=updates,
                slots=[
                    dict(slot=j + 1, n=pop[j].n, prev_n=prev_slots[j],
                         score=r5(tcheby(pop[j], weights[j], bounds_end)))
                    for j in range(size)
                ],
                hv_before=r5(rows[start_n - 2]["hv"]),
                hv_after=r5(rows[end_n - 1]["hv"]),
            ))
    elif name == "SPEA2":
        pop, trace0 = trace_spea2_generation(0, [], history, cfg["archive_size"], rows)
        generations.append(trace0)
        g = 0
        while len(history) < len(rows):
            g += 1
            children = [unique(lambda: tournament(pop, rng, cfg, True)) for _ in range(size)]
            pop, trace = trace_spea2_generation(g, pop, children, cfg["archive_size"], rows)
            generations.append(trace)
    else:
        pop, trace0 = trace_nsga2_generation(0, [], history, size, rows)
        generations.append(trace0)
        g = 0
        while len(history) < len(rows):
            g += 1
            children = [unique(lambda: tournament(pop, rng, cfg, False)) for _ in range(size)]
            pop, trace = trace_nsga2_generation(g, pop, children, size, rows)
            generations.append(trace)

    run["generations"] = generations
    print(name, "verified offspring:", len(history) - size, "generations:", len(generations))
