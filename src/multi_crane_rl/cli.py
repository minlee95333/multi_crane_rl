"""Command line interface: ``multi-crane-rl <command> [options]``.

The CLI is a thin wrapper over the library functions, so anything it does can
also be done from Python::

    from multi_crane_rl import load_config, train
    train(load_config(), episodes=150, outdir="outputs/train")
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from . import __version__
from .config import default_config_text, dump_config, load_config
from .report import gantt_text, schedule_table, summary_table

BASELINE_CHOICES = ['nearest', 'radiusPriority', 'random']


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_sets(pairs: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Parse repeated ``--set key=value`` options (value parsed as YAML)."""
    overrides: Dict[str, Any] = {}
    for pair in pairs or []:
        if '=' not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        key, raw = pair.split('=', 1)
        try:
            overrides[key.strip()] = yaml.safe_load(raw)
        except yaml.YAMLError as exc:  # pragma: no cover - defensive
            raise SystemExit(f"cannot parse --set {key}={raw!r}: {exc}") from exc
    return overrides


def _resolve_device(name: str) -> str:
    """``auto`` picks CUDA, then Apple MPS, then CPU."""
    if name != 'auto':
        return name
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    return 'cpu'


def _cfg(args: argparse.Namespace) -> Dict[str, Any]:
    return load_config(getattr(args, 'config', None), **_parse_sets(getattr(args, 'set', None)))


def _echo(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_config(args: argparse.Namespace) -> int:
    if args.write:
        path = Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(default_config_text(), encoding='utf-8')
        print(f"wrote default config to {path}")
        return 0
    cfg = _cfg(args) if (args.config or args.set) else None
    print(dump_config(cfg), end='')
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    cfg = _cfg(args)
    device = _resolve_device(args.device)
    _echo(f"training {cfg.get('num_cranes')} cranes / {cfg.get('num_lifts')} lifts on {device}")
    result = train(cfg, episodes=args.episodes, outdir=args.outdir, device=device)
    print(f"\nmodel     : {result['modelPath']}")
    print(f"episodes  : {result['trainEpisodes']}  elapsed: {result['elapsedSec']:.1f}s")
    for split in ('seen', 'unseen'):
        if split in result:
            _echo(f"{split} evaluation")
            print(summary_table(result[split]))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import evaluate_model, write_result

    cfg = _cfg(args)
    result = evaluate_model(
        cfg,
        args.model,
        seed_start=args.seed_start,
        seed_count=args.seed_count,
        policies=args.policies,
        device=_resolve_device(args.device),
    )
    print(summary_table(result['out']))
    if args.out:
        print(f"\nwrote {write_result(result, args.out)}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    from .baselines import run_baselines, save_baselines

    cfg = _cfg(args)
    result = run_baselines(cfg, policies=args.policies, seed_start=args.seed_start, seed_count=args.seed_count)
    print(summary_table(result))
    if args.out:
        print(f"\nwrote {save_baselines(result, args.out, args.seed_start, args.seed_count)}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .baselines import demo_episode

    cfg = _cfg(args)
    summary = demo_episode(cfg, policy=args.policy, seed=args.seed)
    print(f"policy={args.policy} seed={args.seed} "
          f"done={summary['done']}/{summary['total']} makespan={summary['makespan']:.1f} min "
          f"hardMask={summary['hardMask']}")
    print()
    print(gantt_text(summary['events']))
    print()
    print(schedule_table(summary['events'], limit=args.limit))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_curriculum(args: argparse.Namespace) -> int:
    from .curriculum import run_curriculum

    cfg = _cfg(args)
    result = run_curriculum(
        cfg,
        args.episodes,
        args.outdir,
        base_seed=args.base_seed,
        seed_runs=args.seed_runs,
        seen_start=args.seen_start,
        seen_count=args.seen_count,
        unseen_start=args.unseen_start,
        unseen_count=args.unseen_count,
        eval_interval=args.eval_interval,
        select_best_checkpoint=not args.no_best_checkpoint,
        device=_resolve_device(args.device),
    )
    print(f"\nmodel: {result['modelPath']}  elapsed: {result['elapsedSec']:.1f}s")
    for level in result['levels']:
        seen = level['seen']['mappo']
        unseen = level['unseen']['mappo']
        print(f"{level['level']['name']:<16} seen={seen['makespan']:.1f} unseen={unseen['makespan']:.1f} "
              f"hardMask={unseen['hardMask']:.0f} complete={unseen['completeRate']:.1f}%")
    return 0


def cmd_repeat(args: argparse.Namespace) -> int:
    from .repeated_validation import run_repeated

    cfg = _cfg(args)
    result = run_repeated(cfg, episodes=args.episodes, outroot=args.outroot, groups=args.groups,
                          device=_resolve_device(args.device))
    print(json.dumps(result['aggregate'], ensure_ascii=False, indent=2))
    print(f"\nsummary: {Path(args.outroot) / 'report_summary.md'}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from .report import format_table
    from .reward_sweep import run_sweep

    cfg = _cfg(args)
    rows = run_sweep(cfg, episodes=args.episodes, p_inter_soft=args.p_inter_soft, p_move=args.p_move,
                     outroot=args.outroot, device=_resolve_device(args.device))
    table = format_table(
        ['pInterSoft', 'pMove', 'seen', 'seen vs nearest %', 'unseen', 'unseen vs nearest %'],
        [
            (r['pInterSoft'], r['pMove'],
             f"{r['seenMakespan']:.2f}" if r['seenMakespan'] is not None else '-',
             f"{r['seenImproveVsNearestPct']:.2f}" if r['seenImproveVsNearestPct'] is not None else '-',
             f"{r['unseenMakespan']:.2f}" if r['unseenMakespan'] is not None else '-',
             f"{r['unseenImproveVsNearestPct']:.2f}" if r['unseenImproveVsNearestPct'] is not None else '-')
            for r in rows
        ],
    )
    print(table)
    print(f"\nsummary: {Path(args.outroot) / 'reward_sweep_summary.json'}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from .fair_compare import run_compare

    result = run_compare(browser=args.browser, pytorch=args.pytorch,
                         fallback_pytorch=args.fallback_pytorch, outdir=args.outdir)
    comp = result['comparison']
    print(f"browser-light unseen makespan : {comp['browser_unseen_mappo_makespan']}")
    print(f"pytorch unseen makespan       : {comp['pytorch_unseen_mappo_makespan']}")
    print(f"delta (pytorch - browser)     : {comp['pytorch_vs_browser_unseen_delta']}")
    print(f"\nreport: {Path(args.outdir) / 'fair_comparison_report.md'}")
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--config', default=None, help='path to config.yaml (default: packaged config)')
    parser.add_argument('--set', action='append', metavar='KEY=VALUE', default=None,
                        help='override a config value, e.g. --set num_cranes=4 --set reward.p_move=-0.05')
    parser.add_argument('--device', default='cpu', help="torch device: cpu, cuda, mps or auto (default: cpu)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='multi-crane-rl',
        description='Multi-crane lift scheduling with MAPPO (PyTorch).',
    )
    parser.add_argument('--version', action='version', version=f'multi-crane-rl {__version__}')
    sub = parser.add_subparsers(dest='command', required=True, metavar='<command>')

    p = sub.add_parser('train', help='train a MAPPO policy')
    _add_common(p)
    p.add_argument('--episodes', type=int, default=None, help='training episodes (default: config train_episodes)')
    p.add_argument('--outdir', default='outputs/train', help='output directory (default: outputs/train)')
    p.set_defaults(func=cmd_train)

    p = sub.add_parser('evaluate', help='evaluate a saved checkpoint against the baselines')
    _add_common(p)
    p.add_argument('--model', required=True, help='path to a .pt checkpoint')
    p.add_argument('--seed-start', type=int, default=201)
    p.add_argument('--seed-count', type=int, default=30)
    p.add_argument('--policies', nargs='+', default=None,
                   choices=['mappo', *BASELINE_CHOICES], help='policies to run (default: all)')
    p.add_argument('--out', default='', help='write the JSON result here')
    p.add_argument('--json', action='store_true', help='print the JSON result')
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser('baselines', help='run the heuristic baselines (no training)')
    _add_common(p)
    p.add_argument('--seed-start', type=int, default=201)
    p.add_argument('--seed-count', type=int, default=10)
    p.add_argument('--policies', nargs='+', default=BASELINE_CHOICES, choices=BASELINE_CHOICES)
    p.add_argument('--out', default='', help='write the JSON result here')
    p.add_argument('--json', action='store_true', help='print the JSON result')
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser('demo', help='run and print one episode as a Gantt chart')
    _add_common(p)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--policy', default='nearest', choices=BASELINE_CHOICES, help='baseline to visualise')
    p.add_argument('--limit', type=int, default=20, help='lifts shown in the schedule table')
    p.add_argument('--json', action='store_true', help='print the full episode JSON')
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser('curriculum', help='2C/12L -> 3C/24L -> 4C/36L curriculum training')
    _add_common(p)
    p.add_argument('--episodes', nargs='+', type=int, default=[60, 90, 120], help='episodes per level')
    p.add_argument('--outdir', default='outputs/curriculum')
    p.add_argument('--base-seed', type=int, default=101)
    p.add_argument('--seed-runs', type=int, default=10)
    p.add_argument('--seen-start', type=int, default=101)
    p.add_argument('--seen-count', type=int, default=10)
    p.add_argument('--unseen-start', type=int, default=301)
    p.add_argument('--unseen-count', type=int, default=20)
    p.add_argument('--eval-interval', type=int, default=0, help='episodes between checkpoint probes; 0 = episodes//5')
    p.add_argument('--no-best-checkpoint', action='store_true', help='keep the final weights instead of the best probe')
    p.set_defaults(func=cmd_curriculum)

    p = sub.add_parser('repeat', help='repeated seed-group validation')
    _add_common(p)
    p.add_argument('--episodes', type=int, default=120)
    p.add_argument('--outroot', default='outputs/repeated')
    p.add_argument('--groups', nargs='+', default=None,
                   help='base:trainCount:seenStart:seenCount:unseenStart:unseenCount')
    p.set_defaults(func=cmd_repeat)

    p = sub.add_parser('sweep', help='reward coefficient sweep')
    _add_common(p)
    p.add_argument('--episodes', type=int, default=120)
    p.add_argument('--p-inter-soft', default='-1,-3,-5')
    p.add_argument('--p-move', default='-0.02,-0.05')
    p.add_argument('--outroot', default='outputs/sweep')
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser('compare', help='browser-light vs PyTorch comparison report')
    p.add_argument('--browser', default='dashboard/curriculum_runs/current_rl_validation_result.json')
    p.add_argument('--pytorch', default='artifacts/outputs_repeated/repeated_experiment_summary.json')
    p.add_argument('--fallback-pytorch', default='artifacts/outputs/pytorch_mappo_validation_result.json')
    p.add_argument('--outdir', default='outputs/fair_compare')
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser('config', help='print or write the default configuration')
    p.add_argument('--config', default=None, help='show this config file instead of the packaged default')
    p.add_argument('--set', action='append', metavar='KEY=VALUE', default=None)
    p.add_argument('--write', default='', metavar='PATH', help='write the packaged default to PATH')
    p.set_defaults(func=cmd_config)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print('\ninterrupted', file=sys.stderr)
        return 130


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
