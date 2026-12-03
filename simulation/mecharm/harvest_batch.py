"""Run independent, seeded fruit layouts, balanced over the 28 apple-mount pairs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime
import itertools
import json
from pathlib import Path
import random
import secrets
from tempfile import TemporaryDirectory

from harvest import REFERENCE_OCCUPANTS, execute_harvest, fruit_layout, harvest_station
from mecharm_twin import MechArmTwin
from mecharm_twin.model import OUTPUT


def layout_key(layout):
    return tuple(layout[mount].split("_")[0] for mount in sorted(layout))


def batch_seeds(size, seed, excluded):
    # Sample without replacement at the fruit-type level. Each full round visits
    # every apple pair once and independently shuffles the remaining six fruits.
    rng = random.Random(seed)
    pairs = list(itertools.combinations(sorted(REFERENCE_OCCUPANTS), 2))
    used = set(excluded)
    chosen = []
    capacity = Counter(tuple(m for m, k in zip(sorted(REFERENCE_OCCUPANTS), key) if k == "apple")
                       for key in used)
    while len(chosen) < size:
        rng.shuffle(pairs)
        needed = set(pairs[:min(len(pairs), size - len(chosen))])
        if any(capacity[pair] >= 20 for pair in needed):
            raise ValueError("Too few unused distractor layouts for the requested balanced batch")
        while needed:
            episode_seed = rng.getrandbits(32)
            layout = fruit_layout(episode_seed)
            key = layout_key(layout)
            pair = tuple(sorted(m for m, name in layout.items() if name.startswith("apple")))
            if pair in needed and key not in used:
                chosen.append(episode_seed)
                used.add(key)
                capacity[pair] += 1
                needed.remove(pair)
    return chosen


def run_trial(folder, seed):
    folder = folder / str(seed)
    folder.mkdir()
    station, layout = harvest_station(seed)
    config = folder / "station.json"
    config.write_text(json.dumps(station))
    with TemporaryDirectory() as model_dir, (folder / "run.log").open("w") as log, redirect_stdout(log):
        twin = MechArmTwin(config, output=model_dir, seed=0)
        try:
            report = execute_harvest(twin, folder, layout, seed)
        finally:
            twin.close()
    row = {key: report[key] for key in ("layout_seed", "layout", "success", "error", "phase",
                                         "mount", "deposits", "max_distractor_motion_mm", "contact_angles_deg")}
    row["picked_distractors"] = [name for name in report["final"]["picked"] if not name.startswith("apple")]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=28)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="Omit fruit-type layouts from an earlier batch summary")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 560 or args.workers < 1:
        parser.error("Choose 1–560 episodes and at least one worker")
    excluded = {layout_key(row["layout"]) for path in args.exclude
                for row in json.loads(path.read_text())["results"]}
    seed = secrets.randbits(32) if args.seed is None else args.seed
    seeds = batch_seeds(args.episodes, seed, excluded)
    folder = OUTPUT / "batches" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps({"batch_seed": seed, "episode_seeds": seeds}))
    print(folder, flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_trial, folder, value): value for value in seeds}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"{len(results)}/{len(seeds)} seed={row['layout_seed']} {row['error'] or 'OK'}", flush=True)
    results.sort(key=lambda row: row["layout_seed"])
    summary = {"batch_seed": seed, "episodes": len(results), "passed": sum(r["success"] for r in results),
               "deposits": sum(len(r["deposits"]) for r in results),
               "max_distractor_motion_mm": max(r["max_distractor_motion_mm"] for r in results),
               "apple_mount_pairs": len({tuple(sorted(m for m, f in r["layout"].items() if f.startswith("apple")))
                                        for r in results}),
               "wrong_picks": sum(len(r["picked_distractors"]) for r in results),
               "max_degrees_from_front": {key: max((angles[key] for row in results for angles in row["contact_angles_deg"]),
                                                   default=None) for key in ("cup_axis", "front_surface", "approach_travel")},
               "results": results}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{summary['passed']} / {len(results)} complete harvests", flush=True)
    return 0 if all(row["success"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
