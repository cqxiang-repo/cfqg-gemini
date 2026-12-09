"""Single-claim, batch, and shared-budget comparison commands."""
import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from cfqg.config import load_config
from cfqg.utils import write_json
from .engine import run
from .fgd import configured_fgd
from .mock import ScriptedTransport
from .schema import Config, FAIR_METHODS, METHODS


def claims_from(path):
    raw = Path(path).read_text(encoding="utf-8-sig")
    if Path(path).suffix.casefold() == ".json":
        rows = json.loads(raw)
        if isinstance(rows, dict):
            rows = rows.get("claims", [rows] if "claim" in rows else None)
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON claim list or a claims object")
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    seen = set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Claim {number} must be an object")
        claim_id = row.get("claim_id", row.get("id", f"C{number:03}"))
        claim = row.get("claim", row.get("original_claim"))
        if isinstance(claim_id, (int, str)) and not isinstance(claim_id, bool):
            claim_id = str(claim_id)
        if not isinstance(claim_id, str) or not claim_id.strip() or claim_id in seen:
            raise ValueError(f"Invalid or duplicate claim ID at row {number}")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(f"Expected a non-empty claim at row {number}")
        seen.add(claim_id)
        yield claim_id, claim


def main(argv=None):
    parser = argparse.ArgumentParser(prog="co_explore_v03")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--claim")
    source.add_argument("--claims", type=Path)
    parser.add_argument("--claim-id", default="C001")
    parser.add_argument("--config", type=Path, help="Shared v0.3 JSON configuration")
    parser.add_argument("--provider-config", type=Path, help="Existing CFQG provider/registry JSON")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--method", choices=METHODS)
    policy.add_argument("--compare", action="store_true", help="Compare the five shared-protocol methods")
    parser.add_argument("--no-guided-actions", action="store_true", help="Co-Explore ablation: open actions only")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--cache-feedback", dest="cache_feedback", action="store_true", default=None,
                       help="Enable feedback from cached results")
    cache.add_argument("--no-cache-feedback", dest="cache_feedback", action="store_false",
                       help="Disable feedback from cached results")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        cfg = Config.load(args.config) if args.config else Config()
        if args.seed is not None:
            cfg.seed = args.seed
        if args.no_guided_actions:
            if args.compare or (args.method or cfg.method) != "co_explore_v03":
                parser.error("--no-guided-actions selects a Co-Explore run, use --method co_explore_v03")
            cfg.search.allow_guided_actions = False
        if args.cache_feedback is not None:
            cfg.search.cache_feedback = args.cache_feedback
        methods = FAIR_METHODS if args.compare else (args.method or cfg.method,)
        rows = [(args.claim_id, args.claim)] if args.claim is not None else list(claims_from(args.claims))
        rows = rows[:args.limit]
        if not rows:
            raise ValueError("No claims supplied")
        provider = None if args.mock or not args.provider_config else load_config(args.provider_config)
        local = configured_fgd(cfg.fgd)
        summary = []
        for claim_id, claim in rows:
            for method in methods:
                result = run(claim, cfg.model_copy(update={"method": method}), claim_id=claim_id,
                             output_dir=args.output_dir, local_fgd=local, legacy_config=provider,
                             transport=ScriptedTransport() if args.mock else None)
                record = dict(result.model_dump(exclude={"challenges", "targets"}),
                              method=method, claim_id=claim_id, challenges=len(result.challenges),
                              target_count=len(result.targets))
                summary.append(record)
                print(json.dumps(record, ensure_ascii=True), flush=True)
        if args.compare:
            from uuid import uuid4
            name = f"comparison_seed_{cfg.seed}_{uuid4().hex}.json"
            write_json(args.output_dir / name, {"software_fixture": args.mock, "methods": list(methods),
                                               "shared_config": cfg.model_dump(mode="json"), "runs": summary})
        return int(any(item["status"] in {"error", "budget_too_small"} for item in summary))
    except (OSError, ValueError, ValidationError) as exc:
        print(f"co_explore_v03: {exc}", file=sys.stderr)
        return 2
