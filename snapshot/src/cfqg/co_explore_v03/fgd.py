"""Use every usable local FrameNet frame before attempting LLM decomposition."""
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from cfqg.utils import digest, normalize


class FrameAdapter:
    def __init__(self, parser, lookup, version):
        self.parser, self.lookup, self.version = parser, lookup, version

    def __call__(self, node, entities):
        slots = {}
        for frame in self.parser(node["text"]):
            try:
                schema = self.lookup(frame.name)
            except LookupError:
                continue
            if not schema:
                continue
            for name, (kind, definition) in sorted(schema.items()):
                if kind.casefold() not in {"core", "peripheral"} or not definition.strip():
                    continue
                key = (frame.name, name)
                associated = set()
                for role, value in frame.values:
                    if role.casefold() == name.casefold() and value and value in node["text"]:
                        associated.update(ref for ref, entity in entities.items()
                                          if normalize(value) in {normalize(ref), normalize(entity["label"])})
                if key not in slots:
                    slots[key] = {"frame_id": frame.name, "fe_name": name, "meaning": definition.strip()[:300],
                                  "bound_refs": [], "source": "framenet", "fe_type": kind.casefold()}
                slots[key]["bound_refs"] = sorted(associated | set(slots[key]["bound_refs"]))
        groups = defaultdict(list)
        for slot in slots.values():
            groups[slot["fe_type"], slot["frame_id"]].append(slot)
        return [slot for kind in ("core", "peripheral")
                for round_slots in zip_longest(*(group for (tier, _), group in groups.items() if tier == kind))
                for slot in round_slots if slot is not None]


def configured_fgd(config):
    if not config.fst_path:
        if config.nltk_data:
            raise ValueError("FGD nltk_data also requires a local fst_path")
        return None
    if not config.nltk_data:
        raise ValueError("FGD fst_path also requires a local nltk_data directory")
    try:
        import nltk
        from nltk.corpus.reader.framenet import FramenetCorpusReader, FramenetError
        from CFQG_FUNDAMENTAL_ALGORITHM.frame_backend import FSTParser, FrameNetLookup
    except ImportError as exc:
        raise ValueError("Use the CFQG V2 inference environment for local FGD") from exc

    corpora = Path(config.nltk_data) / "corpora"
    for asset in ("wordnet.zip", "omw-1.4.zip"):
        if not (corpora / asset).is_file():
            raise ValueError(f"Local FST corpus is missing: {corpora / asset}")
    corpus_path = corpora / "framenet_v17"
    if not (corpus_path / "frameIndex.xml").is_file():
        raise ValueError(f"Local FrameNet 1.7 is missing: {corpus_path}")
    nltk_path = str(Path(config.nltk_data))
    if nltk_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_path)
    lookup = FrameNetLookup(FramenetCorpusReader(str(corpus_path), r".*\.xml"))
    parser = FSTParser(config.fst_path, config.device)
    version = digest({"framenet": "1.7", "fst_config": (Path(config.fst_path) / "config.json").read_text(encoding="utf-8"),
                      "device": config.device})
    def local_lookup(name):
        try:
            return lookup(name)
        except FramenetError as exc:
            raise LookupError(str(exc)) from exc

    return FrameAdapter(parser, local_lookup, version)
