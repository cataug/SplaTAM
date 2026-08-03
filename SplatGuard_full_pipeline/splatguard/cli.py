from __future__ import annotations

import argparse
import sys

from .constants import ensure_directories
from .pipeline import (
    FINAL_MANIFEST_PATH,
    MANIFEST_PATH,
    build_manifest,
    build_reports,
    collect_and_label,
    doctor,
    manifest_status,
    optimize_policies,
    run_fast_ablations,
    run_gpu_smoke,
    run_manifest,
    train_models,
)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description='SplatGuard complete experimental pipeline')
    sub = root.add_subparsers(dest='command', required=True)

    sub.add_parser('doctor')
    sub.add_parser('smoke-gpu')
    sub.add_parser('build-baseline')
    sub.add_parser('build-final')

    run_base = sub.add_parser('run-baseline')
    run_base.add_argument('--max-hours', type=float, default=0.0)
    run_base.add_argument('--retry-failed', action='store_true')

    run_final = sub.add_parser('run-final')
    run_final.add_argument('--max-hours', type=float, default=0.0)
    run_final.add_argument('--retry-failed', action='store_true')

    status = sub.add_parser('status')
    status.add_argument('--final', action='store_true')

    label = sub.add_parser('label')
    label.add_argument('--horizon', type=int, default=10)

    train = sub.add_parser('train')
    train.add_argument('--window', type=int, default=10)

    sub.add_parser('optimize')
    sub.add_parser('ablate')
    sub.add_parser('report')
    return root


def main(argv: list[str] | None = None) -> int:
    ensure_directories()
    args = parser().parse_args(argv)
    if args.command == 'doctor':
        return 0 if doctor() else 2
    if args.command == 'smoke-gpu':
        return 0 if run_gpu_smoke() else 3
    if args.command == 'build-baseline':
        build_manifest(final=False)
    elif args.command == 'build-final':
        build_manifest(final=True)
    elif args.command == 'run-baseline':
        run_manifest(MANIFEST_PATH, max_hours=args.max_hours, retry_failed=args.retry_failed)
    elif args.command == 'run-final':
        run_manifest(FINAL_MANIFEST_PATH, max_hours=args.max_hours, retry_failed=args.retry_failed)
    elif args.command == 'status':
        manifest_status(FINAL_MANIFEST_PATH if args.final else MANIFEST_PATH)
    elif args.command == 'label':
        collect_and_label(horizon=args.horizon)
    elif args.command == 'train':
        train_models(window=args.window)
    elif args.command == 'optimize':
        optimize_policies()
    elif args.command == 'ablate':
        run_fast_ablations()
    elif args.command == 'report':
        build_reports()
    else:
        raise RuntimeError(args.command)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
