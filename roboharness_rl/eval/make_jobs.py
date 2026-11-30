"""Generate benchmark jobs from release seed splits or LIBERO states."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["rl", "clean_eval", "published_eval"], required=True)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--count", type=int, default=0, help="seeds per task; 0 means all")
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--libero", help="comma-separated states, or inclusive ranges such as 11-12")
    a = ap.parse_args()
    if a.count < 0 or a.copies < 1:
        ap.error("count must be nonnegative and copies positive")
    if a.libero:
        try:
            states = sorted({s for part in a.libero.split(",") for s in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})
        except ValueError:
            ap.error("invalid LIBERO states")
        allowed = range(11, 50) if a.split == "rl" else range(1, 11)
        if not states or any(s not in allowed for s in states):
            ap.error("LIBERO training states are 11-49; evaluation states are 1-10")
        tasks = [f"libero_{family}_{variant}/{i}" for family in ["spatial", "object", "goal", "10"] for variant in ["task", "swap"] for i in range(10)]
        seeds = {t: states for t in tasks}
    else:
        data = json.loads((Path(__file__).resolve().parents[2] / "configs/seeds.json").read_text())
        seeds = {t: v[a.split] for t, v in data.items()}
    tasks = [l.strip() for l in a.tasks.read_text().splitlines() if l.strip() and not l.startswith("#")] if a.tasks else sorted(seeds)
    for t in tasks:
        if t not in seeds:
            ap.error(f"unknown task: {t}")
    for t in tasks:
        for seed in seeds[t][:a.count or None]:
            for c in range(a.copies):
                print(t, seed, f"{t.replace('/', '_t')}__s{seed}__r{c}")


if __name__ == "__main__":
    main()
