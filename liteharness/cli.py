"""Run the packaged LiteHarness; no external agent runtime is imported."""
import argparse
import os
from pathlib import Path
import shlex
import sys
from .runtime import layout

def main():
    args = sys.argv[1:]
    commands = ('run', 'doctor', 'backend-env', 'source-identity', 'warmup', 'validate', 'plan', 'preflight',
                'launch', 'retry', 'status', 'stop', 'providers', 'baselines', 'lock',
                'revalidate', 'evaluate', 'trace-validate')
    parser = argparse.ArgumentParser(prog='liteharness', description='LiteHarness self-contained RL/evaluation runtime')
    parser.add_argument('command', choices=commands)
    if not args or args[0] in ('--help', '-h'):
        parser.print_help()
        return 0
    if args[0] not in commands:
        parser.error('unsupported command: ' + args[0])
    if args[0] == 'source-identity':
        command_parser = argparse.ArgumentParser(prog='liteharness source-identity')
        command_parser.parse_args(args[1:])
        from .runtime import source_identity
        print(source_identity())
        return 0
    if args[0] == 'warmup':
        command_parser = argparse.ArgumentParser(prog='liteharness warmup')
        command_parser.add_argument('output_dir', type=Path)
        warmup_args = command_parser.parse_args(args[1:])
        from .runtime import warmup_curobo
        return warmup_curobo(warmup_args.output_dir)
    if args[:1] == ['run'] and ('--env' in args or any(x.startswith('--env=') for x in args)):
        environment = next((x.split('=', 1)[1] for x in args if x.startswith('--env=')), None)
        if environment is None and '--env' in args and args.index('--env') + 1 < len(args):
            environment = args[args.index('--env') + 1]
        if environment in ('robotwin', 'libero') and '--emit' not in args:
            args += ['--emit', 'jsonl']
    if args == ['backend-env']:
        for key, value in layout().items():
            print(f'export {key}={shlex.quote(value)}')
        return 0
    os.environ.setdefault('LITEHARNESS_WORKSPACE_ROOT', str(Path.cwd()))
    from .orchestrator.cli import main as runtime_main
    return runtime_main(args)
