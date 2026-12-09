"""Run bounded explicit or seeded semantic exploration and persist its evidence."""
import argparse
import json
import sys
from pathlib import Path

from cfqg.co_explore_v03.cli import claims_from
from cfqg.config import load_config
from cfqg.utils import read_json
from .fgd import configure
from .mock import MockTransport
from .runner import run
from .schema import Config


def actions_from(path):
    if path is None:
        return []
    steps = read_json(path)
    if not isinstance(steps, list):
        raise ValueError("Actions file must be a JSON array of [node_id, relation] pairs.")
    for row in steps:
        if (not isinstance(row, list) or len(row) != 2
                or not all(isinstance(value, str) and value.strip() for value in row)):
            raise ValueError("Each action must have two nonempty strings [node_id, relation].")
    return [tuple(row) for row in steps]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="co_explore_v04")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--claim")
    source.add_argument("--claims", type=Path)
    parser.add_argument("--claim-id", default="C001")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--provider-config", type=Path)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--actions-file", type=Path)
    commands.add_argument("--open-steps", type=int, choices=range(4), default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock-replay", type=Path, help="Replay roots from previously recorded v0.3 snapshots.")
    args = parser.parse_args(argv)

    if args.mock_replay and not args.mock:
        parser.error("--mock-replay requires --mock")
    if not args.mock and not args.provider_config:
        parser.error("Choose --mock or provide --provider-config.")
    try:
        config = Config.load(args.config) if args.config else Config()
        rows = [(args.claim_id, args.claim)] if args.claim is not None else list(claims_from(args.claims))
        if not rows:
            raise ValueError("No claim rows supplied.")
        actions = actions_from(args.actions_file)
        legacy = load_config(args.provider_config) if not args.mock else None
        transport = (MockTransport.from_archive(args.mock_replay) if args.mock_replay else MockTransport()) if args.mock else None
        local = configure(config.fgd)
        exit_code = 0
        for claim_id, claim in rows:
            session = run(claim, config, claim_id=claim_id, output_dir=args.output_dir, legacy=legacy,
                          transport=transport, local=local, actions=actions, open_steps=args.open_steps)
            print(json.dumps({"claim_id": claim_id, "status": session.status, "mode": session.mode,
                              "nodes": len(session.graph.nodes), "slots": len(session.graph.slots),
                              "usage": session.snapshot()["usage"], "run_dir": str(session.trace.directory)}), flush=True)
            exit_code = max(exit_code, int(session.status != "completed"))
        return exit_code
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"co_explore_v04: {exc}", file=sys.stderr)
        return 2
