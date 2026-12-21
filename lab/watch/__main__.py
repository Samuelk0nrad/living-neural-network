"""Watch a brain live: one brain in one simulated body, in the browser.

    uv run -m lab.watch                                   # noise brain in the tracker
    uv run -m lab.watch planner --world drone --seed 3    # another brain, body and seed
    uv run -m lab.watch "planner:rate=0.1" --world "tracker:y_motor=False"
    uv run -m lab.watch noise --port 8770 --no-browser    # serve only, open the URL yourself
    uv run -m lab.watch --results                         # open the research dashboard
    uv run -m lab.watch --live-3d                         # run pretrained models in 3D
    uv run -m lab.watch --bench-results                   # open the full benchmark
    uv run -m lab.watch stack --keep bird --world quad    # start or resume a saved life
    uv run -m lab.watch --keep bird                       # restore brain, body and charts

At /live.html each tab runs private model trials. Select the seed and
body there. The positional brain, --world, --seed and --keep options
configure only the original session at /. The research dashboard at
/dashboard.html displays saved measurements and notes. For every
brain's benchmark scores, the research tree, learning curves, recorded flights
and lab notes, open /results.html. Its "Watch it live" button restarts the live
view with the selected brain and body.

In the original viewer the brain keeps living while you watch. You can
pause, step and change speed (real time = 50 ticks per second, 4x, 16x, as fast as
possible); move the brain into another body (bodies already visited are kept and
resumed with the same wiring); fault the cables of any plugged-in port (flip or swap
motors, fail or heal sensors); trigger the world's own events (plug and unplug
tracker devices, swap the forager's rule, give it a nose, grow the arm); let the
world's hand-written expert drive for comparison; and start over with a fresh brain.

The original performance chart uses the bench's scale over the last 30 simulated seconds:
0 = the better of doing nothing and moving randomly, 1 = the expert. Both references
are shadow copies of the same world with the same seed and the same world events.
"""

import argparse
import os
import threading
import webbrowser
from contextlib import ExitStack

# One brain, one thread: NumPy threads would only fight each other over tiny arrays.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import uvicorn


def main():
    parser = argparse.ArgumentParser(
        prog="python -m lab.watch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("brain", nargs="?", default="noise", help="brain spec, as for lab.bench (default: noise)")
    parser.add_argument("--world", default="tracker", help="first body, e.g. drone or tracker:blink=True")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    page = parser.add_mutually_exclusive_group()
    page.add_argument(
        "--live-3d",
        dest="page",
        action="store_const",
        const="/live.html",
        help="open a private 3D trial of the pretrained models",
    )
    page.add_argument(
        "--results",
        "--dashboard",
        dest="page",
        action="store_const",
        const="/dashboard.html",
        help="open the research dashboard",
    )
    page.add_argument(
        "--bench-results",
        dest="page",
        action="store_const",
        const="/results.html",
        help="open the full benchmark and recorded flights",
    )
    parser.set_defaults(page="")
    parser.add_argument(
        "--keep",
        metavar="NAME",
        help="resume a private local life, or create one with the supplied brain, seed and world",
    )
    args = parser.parse_args()

    from .archive import LifeFile
    from .server import make_app
    from .storage import LiveSession

    with ExitStack() as context:
        try:
            archive = context.enter_context(LifeFile(args.keep)) if args.keep is not None else None
            session = LiveSession(args.brain, args.world, args.seed, archive=archive)
        except (ValueError, SyntaxError, TypeError, OSError) as error:
            parser.error(str(error))
        if archive is not None:
            action = "Resuming" if session.saved["tick"] is not None else "Starting"
            print(f"{action} {archive.label!r} at tick {session.ticks}. Local state in {archive.folder}")
        url = f"http://{args.host}:{args.port}"
        print(f"Watching {session.spec} in {session.body.key} at {url}  (Ctrl+C to stop)")
        print(f"Live 3D model trials at {url}/live.html")
        print(f"Research dashboard at {url}/dashboard.html")
        print(f"Benchmark results at {url}/results.html")
        if not args.no_browser:
            threading.Timer(1.0, webbrowser.open, [url + args.page]).start()
        uvicorn.run(make_app(session), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
