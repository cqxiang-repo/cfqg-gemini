"""Append-only diagnostics and snapshots written with atomic replacement."""
import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from cfqg.utils import utc_now


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def safe_id(value):
    if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value) and not re.fullmatch(
        r"(?i:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", value
    ):
        return value
    from cfqg.utils import digest
    return "claim_" + digest(value)[:16]


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Trace:
    def __init__(self, config, claim_id, output_root):
        self.config = config
        self.run_id = uuid4().hex
        self.started_at = utc_now()
        self.step = self.seq = 0
        self.rejected_count = 0
        self.secrets = ()
        self.directory = None
        if output_root is not None:
            self.directory = (Path(output_root) / config.method / safe_id(claim_id)
                              / f"seed_{config.seed}" / self.run_id).resolve()
            self.directory.mkdir(parents=True)

    def scrub(self, value):
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, list):
            return [self.scrub(item) for item in value]
        if isinstance(value, dict):
            return {key: self.scrub(item) for key, item in value.items()}
        return value

    def append(self, file, data):
        if self.directory:
            with (self.directory / file).open("a", encoding="utf-8") as stream:
                stream.write(dumps(self.scrub(data)) + "\n")
                stream.flush()

    def event(self, name, **payload):
        self.seq += 1
        if self.config.output.save_trace:
            self.append("trace.jsonl", {"event_seq": self.seq, "step": self.step,
                                        "event": name, "run_id": self.run_id, "payload": payload})

    def reject(self, stage, reason, **details):
        self.rejected_count += 1
        self.event("error", stage=stage, reason=str(reason), **details)

    def snapshot(self, name, data):
        if self.directory:
            dest = self.directory / name
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(self.scrub(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.replace(dest)


def replay_trace(path):
    """Return state from the last complete commit, even after a partial JSONL write."""
    state, sequence = {}, 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["event_seq"] != sequence + 1:
                raise ValueError("trace event sequence is discontinuous")
            sequence += 1
            if event["event"] == "state_committed":
                state.update(event["payload"])
    return state
