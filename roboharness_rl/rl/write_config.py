
"""Record what an experiment directory was made with: python -m roboharness_rl.rl.write_config DIR STAGE KEY=VALUE ...

Merges {STAGE: {KEY: VALUE, ..., "commit": ..., "dirty": ..., "time": ...}} into DIR/config.json (one file per
experiment directory; a stage run twice keeps a list of its entries). Values that parse as JSON are stored as JSON.
"""
import datetime
import json
import os
import subprocess
import sys


def git(*args):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if not os.path.exists(os.path.join(root, ".git")):
        return ""
    try:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, stage = sys.argv[1], sys.argv[2]
    entry = {}
    for kv in sys.argv[3:]:
        k, _, v = kv.partition("=")
        try:
            entry[k] = json.loads(v)
        except ValueError:
            entry[k] = v
    entry.update(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                 time=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "config.json")
    cfg = json.load(open(path)) if os.path.exists(path) else {}
    if stage in cfg:
        cfg[stage] = (cfg[stage] if isinstance(cfg[stage], list) else [cfg[stage]]) + [entry]
    else:
        cfg[stage] = entry
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
