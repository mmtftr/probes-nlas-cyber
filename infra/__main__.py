"""The command line.

    python -m infra list                                   list experiments and their stages
    python -m infra run <experiment> [<stage>] [--rerun]   run one stage, or all in definition order
    python -m infra figures [<experiment>]                 draw light and dark figures from result tables
"""
import argparse
import sys

from infra import paths
from infra.experiment import load_experiment


def list_experiments() -> int:
    """Print every experiment and its stages in definition order."""
    for name in paths.experiments():
        stages = load_experiment(name).stages()
        print(f"{name}: {', '.join(stages)}")
    return 0


def run(name: str, stage: str | None, rerun: bool) -> int:
    """Run one stage of an experiment, or all of them in definition order."""
    experiment = load_experiment(name)()
    stages = experiment.stages()
    if stage is not None and stage not in stages:
        print(f"{name} has no stage {stage!r}; its stages are {stages}", file=sys.stderr)
        return 1
    for each in [stage] if stage else stages:
        getattr(experiment, each)(rerun=rerun)
    return 0


def figures(experiment: str | None) -> int:
    """Draw both themes of each figure in experiment and definition order."""
    try:
        from infra.figures import load_figures
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("The figures group of pyproject.toml is missing.", file=sys.stderr)
        return 1
    for name in [experiment] if experiment else paths.experiments_with_figures():
        for figure in load_figures(name):
            for path in figure().render():
                print(path.relative_to(paths.REPO))
    return 0


def main() -> int:
    """Parse the command line (see the module doc) and run it; returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m infra")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list experiments and their stages")
    run_parser = commands.add_parser("run", help="run one stage or all stages of an experiment")
    run_parser.add_argument("experiment")
    run_parser.add_argument("stage", nargs="?")
    run_parser.add_argument("--rerun", action="store_true")
    fig_parser = commands.add_parser("figures", help="render figures from saved result tables")
    fig_parser.add_argument("experiment", nargs="?")
    args = parser.parse_args()
    if args.command == "list":
        return list_experiments()
    if args.command == "run":
        return run(args.experiment, args.stage, args.rerun)
    return figures(args.experiment)


if __name__ == "__main__":
    sys.exit(main())
