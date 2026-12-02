"""CLI entrypoint: python -m tacs.v2_demo [--dataset oxford_iiit_pets|caltech101] [--port 7860]."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import webbrowser

from .artifacts import DATASETS
from .engine import V2DemoEngine
from .server import DemoController, create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive step-by-step web demo for Two-Stage Improved v2 (Caltech-101 & Oxford-IIIT Pets)."
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default="oxford_iiit_pets",
        help="Initial dataset to load (default: oxford_iiit_pets).",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    parser.add_argument("--headless", action="store_true", help="Run a single headless inference and print JSON.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    spec = DATASETS[args.dataset]
    max_pos = spec.validation_size if args.split == "validation" else spec.test_size
    if args.headless and not (0 <= args.position < max_pos):
        print(f"Error: position {args.position} out of range for {args.dataset}/{args.split} (0..{max_pos-1})", file=sys.stderr)
        return 1

    if args.headless:
        engine = V2DemoEngine(args.dataset, device=args.device)
        image, meta = engine.split_image(args.split, args.position)
        report = engine.predict(image, meta)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(text, encoding="utf-8")
            print(f"Saved trace JSON to {args.output_json}")
        else:
            print(text)
        return 0

    controller = DemoController(initial_dataset=args.dataset, device=args.device)
    server = create_server(controller, host=args.host, port=args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"\n============================================================", flush=True)
    print(f"  Two-Stage Improved v2 — Interactive Step-by-Step Demo", flush=True)
    print(f"  URL    : {url}", flush=True)
    print(f"  Dataset: {spec.title} ({spec.num_classes} classes, pool={spec.pool_size})", flush=True)
    print(f"  Device : {controller.engine.device} (AMP={controller.engine.amp})", flush=True)
    print(f"  Nhấn Ctrl+C để dừng server.", flush=True)
    print(f"============================================================\n", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang dừng demo server…", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
