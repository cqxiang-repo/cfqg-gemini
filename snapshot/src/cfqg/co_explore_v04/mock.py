"""Offline smoke transport, with no implied semantic quality."""
import json
from pathlib import Path
import re

from cfqg.utils import read_json
from .schema import names


class MockTransport:
    mode = "mock"
    model = "scripted-mock"

    def __init__(self, replay=None):
        self.replay = replay or {}
        if self.replay:
            self.mode = "mock_archive_replay"

    @classmethod
    def from_archive(cls, directory):
        roots = {}
        for path in sorted(Path(directory).glob("*__co_explore_v03.json")):
            record = read_json(path)
            graph = record["semantic_graph"]
            root = next(node for node in graph["nodes"] if node["id"] == graph["root_id"])
            claim = record["claim"]["original_claim"]
            # The archived draft is a smoke input; don't synthesize semantic episodes from it.
            text = re.sub(r"^A claims to be ", "A is ", root["text"])
            text = re.sub(r"^A claims that ", "", text)
            roots[claim] = fixture_analysis(text, root["kind"], root["atomic_roles"]["x"])
        if not roots:
            raise ValueError("No compatible v0.3 evidence snapshots found in --mock-replay.")
        return cls(roots)

    def request(self, call, call_id):
        if call.stage == "analysis":
            if self.replay and call.user not in self.replay:
                return json.dumps({"unsupported": "Claim has no archived fixture."}), {}
            data = self.replay.get(call.user) or surface_fixture(call.user)
        else:
            # Standalone Mock has no semantic oracle.
            data = {"candidates": []}
        return json.dumps(data, ensure_ascii=False), {}


def fixture_analysis(text, kind, focal):
    roles = names(text)
    x = focal if focal in roles else ("A" if "A" in roles else None)
    return dict(text=text, kind=kind, x=x, others=sorted(roles - {x}) if x else [])


def surface_fixture(claim):
    text = re.sub(r"^(?:我|I\b)", "A ", claim, flags=re.I).strip()
    text = re.sub(r"你|\byou\b", " B ", text, flags=re.I)
    return fixture_analysis(text, "situation", None)
