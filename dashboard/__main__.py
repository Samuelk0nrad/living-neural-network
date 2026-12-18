"""Start the live dashboard: `uv run -m dashboard`."""

import os

# NumPy would otherwise split every tiny operation of a 1000-neuron network
# across all CPU cores, and the threads spend more time waiting on each other
# than computing. Must be set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import threading  # noqa: E402
import webbrowser  # noqa: E402

import uvicorn  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Live 3D dashboard for the spiking network")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Dashboard running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run("dashboard.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
