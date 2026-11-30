# verl integration

Base: https://github.com/volcengine/verl
Commit: `8718ca30a3f002f93b7c4fd99b9b2506718681bc`.

`roboharness_rl.patch` registers replay training and imports the extensions in `roboharness_rl.rl`.
Run `bash scripts/setup_verl.sh` in a compatible training environment.
The installer refuses patch conflicts and does not install dependencies.
The upstream Apache-2.0 license is included here.

The install location is the first script argument, then `VERL_SOURCE_ROOT`, then
the default `third_party/verl/src` directory. Existing Git worktrees are supported.
Re-running the installer recognizes an already-applied patch; conflicting or
partially patched sources require a clean checkout instead of overwriting edits.

The patch was checked against a clean checkout of the pinned commit. Its eight
modified files match the checkout used by the GPU smoke run byte for byte.
Optional diagnostic hooks, including gradient dumps, are disabled by default;
any diagnostic output belongs in local run directories, outside the source export.
