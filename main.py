"""Start AI Racing League, train a driver or reproduce the experiments."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        # A first run also works on machines without a graphics display.
        argv = ["race", "--bundled", "--headless", "--laps", "1", "--seed", "440"]
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use 'python main.py train --help' or 'python main.py race --help' for settings.",
    )
    parser.add_argument("command", choices=("race", "train", "web", "evaluate", "curve"),
                        help="race drivers, train, open the browser game or print experiment CSV")
    command = parser.parse_args(argv[:1]).command
    args = argv[1:]
    if command in ("train", "race"):
        if command == "train":
            from support.train import main as run
        else:
            from support.race import main as run
        run(args)
        return

    if args:
        parser.error(f"{command} takes no additional arguments")
    if command == "web":
        import webbrowser
        game = Path(__file__).resolve().parent / "support" / "index.html"
        if not game.is_file():
            raise SystemExit(f"Browser game missing: {game}")
        if not webbrowser.open(game.as_uri()):
            print(f"Open this file in your browser: {game}")
    elif command == "evaluate":
        from support.evaluate import main as evaluate
        evaluate()
    else:
        from support.learning_curve import main as curve
        curve()


if __name__ == "__main__":
    main()
