"""Command line: ``python3 -m prednet <command> ...`` (run from the project root).

Commands
--------
train CONFIG [--set key=value ...]
    Train with a YAML config. A new run folder is created for every call.

predict RUN_DIR [--checkpoint N|PATH] [--stimulus NAME ... | --list LIST]
    Predict with a checkpoint of a run (default: the latest one), using the
    settings saved in RUN_DIR/config.yaml. --stimulus takes names from the
    stimuli catalog and can be repeated.

predict --config CONFIG --weights PTH --list LIST --out DIR
    Predict with any weights file (e.g. old models that have no run folder).

batch CONFIG [--set key=value ...]  |  batch --resume BATCH_DIR
    Train several datasets / repeats and test them on stimuli (see batch.py).

stimuli [NAME ...]
    List the stimuli in the catalog, or show the frames of the given ones.

prepare VIDEO --out DIR [options]
    Cut a video into frames and write train_list.txt / test_list.txt.

flow PRED_DIR [--pair A:B] [--set key=value ...]
    Lucas-Kanade flow between test_<A>.jpg and test_<B>.jpg of a prediction
    folder and its rotation around the centre (default pair 19y_0:19y_1).

flow-scan DIR [DIR ...] [--pair A:B] [--set key=value ...] [--csv FILE]
    Flow of every prediction folder under the DIRs (e.g. batch folders), one
    row per run / checkpoint / stimulus / pair. Writes DIR/flow_scan.csv.

config [CONFIG] [--set key=value ...]
    Print the full config (defaults filled in) without running anything.

Examples
--------
    python3 -m prednet train configs/sample.yaml --set train.period=40
    python3 -m prednet predict $PREDNET_RUNS/2026-11-05_1430_sample
    python3 -m prednet predict RUN_DIR --stimulus bht --stimulus bht_rev
    python3 -m prednet batch configs/benham_batch.yaml
"""

import argparse
import os
import sys

import yaml

from . import config as config_mod


def _add_set(p):
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="override a config value, e.g. train.period=40000 (repeatable)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m prednet",
                                     description="PredNet in PyTorch")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train a model")
    p.add_argument("config", help="YAML config file")
    _add_set(p)

    p = sub.add_parser("predict", help="predict frames with a trained model")
    p.add_argument("run_dir", nargs="?", help="run folder made by train")
    p.add_argument("--checkpoint", help="frame number in checkpoints/, or a .pth path")
    p.add_argument("--list", dest="test_list", help="list of frames to predict")
    p.add_argument("--stimulus", action="append", default=[],
                   help="stimulus name from the catalog (repeatable)")
    p.add_argument("--config", help="config file (when not using a run folder)")
    p.add_argument("--weights", help=".pth file (when not using a run folder)")
    p.add_argument("--out", help="output folder (when not using a run folder)")
    _add_set(p)

    p = sub.add_parser("batch", help="repeated training and testing")
    p.add_argument("config", nargs="?", help="YAML config with a batch section")
    p.add_argument("--resume", metavar="BATCH_DIR", help="continue a stopped batch")
    _add_set(p)

    p = sub.add_parser("stimuli", help="list or show test stimuli")
    p.add_argument("names", nargs="*")
    p.add_argument("--catalog", default=None, help="catalog file (default: predict.stimuli_catalog)")

    p = sub.add_parser("prepare", help="cut a video into frames")
    p.add_argument("video")
    p.add_argument("--out", required=True, help="folder for the frames")
    p.add_argument("--width", type=int, default=-1, help="resize width (keep aspect if no height)")
    p.add_argument("--height", type=int, default=-1, help="resize height")
    p.add_argument("--test-ratio", type=float, default=0.1,
                   help="fraction of frames at the end used for test_list.txt")
    p.add_argument("--prefix", default="frame", help="file name prefix")
    p.add_argument("--crop", choices=["center"], default=None,
                   help="cut the centred square out of each frame before resizing")

    p = sub.add_parser("flow", help="optical flow and rotation of predictions")
    p.add_argument("pred_dirs", nargs="+", help="prediction folder(s)")
    p.add_argument("--pair", action="append", default=[], metavar="A:B",
                   help="frames test_A.jpg -> test_B.jpg (repeatable; default 19y_0:19y_1)")
    p.add_argument("--set", dest="flow_sets", action="append", default=[], metavar="KEY=VALUE",
                   help="Lucas-Kanade parameter (see prednet/flow.py)")
    p.add_argument("--scale", type=float, default=10.0, help="arrow scale in flow.png")
    p.add_argument("--no-save", action="store_true", help="only print the summary")

    p = sub.add_parser("flow-scan", help="flow of all predictions under folders")
    p.add_argument("roots", nargs="+", help="batch or run folder(s)")
    p.add_argument("--pair", action="append", default=[], metavar="A:B")
    p.add_argument("--set", dest="flow_sets", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--csv", help="output CSV (default ROOT/flow_scan.csv of the first root)")
    p.add_argument("--save", action="store_true", help="also write flow_<A>_<B>/ in each folder")

    p = sub.add_parser("config", help="print the effective config")
    p.add_argument("config", nargs="?")
    _add_set(p)

    args = parser.parse_args(argv)

    if args.command == "train":
        from .train import train
        cfg = config_mod.load_config(args.config, args.overrides)
        train(cfg)

    elif args.command == "predict":
        from .predict import predict, predict_run
        if args.run_dir:
            cfg = config_mod.load_config(os.path.join(args.run_dir, "config.yaml"), args.overrides)
            if args.stimulus and args.test_list:
                parser.error("give --stimulus or --list, not both")
            for stim in args.stimulus or [None]:
                predict_run(cfg, args.run_dir, args.checkpoint, args.test_list, stimulus=stim)
        else:
            if not (args.config and args.weights and args.out) or \
                    bool(args.test_list) == bool(args.stimulus) or len(args.stimulus) > 1:
                parser.error("without RUN_DIR, give --config, --weights, --out and "
                             "either --list or one --stimulus")
            cfg = config_mod.load_config(args.config, args.overrides)
            source = args.test_list
            if args.stimulus:
                from .stimuli import stimulus_entries
                source = stimulus_entries(args.stimulus[0], cfg["predict"]["stimuli_catalog"])
            predict(cfg, args.weights, source, args.out)

    elif args.command == "batch":
        from .batch import resume_batch, run_batch
        if args.resume:
            if args.config or args.overrides:
                parser.error("--resume uses the saved batch.yaml; give no config or --set")
            resume_batch(args.resume)
        else:
            if not args.config:
                parser.error("give a config file or --resume BATCH_DIR")
            run_batch(config_mod.load_config(args.config, args.overrides))

    elif args.command == "stimuli":
        from . import stimuli as stim_mod
        path = args.catalog or config_mod.DEFAULTS["predict"]["stimuli_catalog"]
        catalog = stim_mod.load_catalog(path)
        if not args.names:
            for name, e in catalog.items():
                n = e.get("length", len(stim_mod.unroll(e["frames"])))
                print("%-22s %4d frames  %s" % (name, n, e.get("note", "")))
        for name in args.names:
            entries = stim_mod.expand(catalog, name, os.path.dirname(os.path.abspath(path)))
            print("%s (%d frames):" % (name, len(entries)))
            for e in entries:
                print("  " + e[0])

    elif args.command == "flow":
        from .flow import flow_dir, format_summary, parse_params
        params = parse_params(args.flow_sets)
        for d in args.pred_dirs:
            for pair in args.pair or ["19y_0:19y_1"]:
                s = flow_dir(d, pair, params, save=not args.no_save, scale=args.scale)
                print("%s  %s  %s" % (d, pair, format_summary(s)))

    elif args.command == "flow-scan":
        from .flow import parse_params, scan, write_scan
        rows = scan(args.roots, args.pair or ["19y_0:19y_1"], parse_params(args.flow_sets),
                    save=args.save)
        path = args.csv or os.path.join(args.roots[0], "flow_scan.csv")
        write_scan(rows, path)
        for r in rows:
            print("%-14s seed=%-6s ck=%-6s %-16s %-12s n=%-4d t=%+.4f |t|=%.4f cw=%.2f" % (
                r["run"], r["seed"], r["checkpoint"], r["stimulus"], r["pair"], r["n"],
                r["tangential_mean"], r["tangential_abs_mean"], r["clockwise_fraction"]))
        print("Wrote", path)

    elif args.command == "prepare":
        from .prepare import prepare
        prepare(args.video, args.out, width=args.width, height=args.height,
                test_ratio=args.test_ratio, prefix=args.prefix, crop=args.crop)

    elif args.command == "config":
        cfg = config_mod.load_config(args.config, args.overrides)
        yaml.safe_dump(cfg, sys.stdout, sort_keys=False, default_flow_style=False)


if __name__ == "__main__":
    main()
