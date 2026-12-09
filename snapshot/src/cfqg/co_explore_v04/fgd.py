"""Preserve FST detections separately from FrameNet definitions."""
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
import re
from time import perf_counter

from cfqg.co_explore_v03.fgd import configured_fgd
from cfqg.utils import digest


def literal_value(text, value):
    if not isinstance(value, str) or not value.strip():
        return None
    pattern = r"(?<!\w)" if value.strip()[0].isalnum() else ""
    pattern += r"\s+".join(re.escape(part) for part in value.split())
    pattern += r"(?!\w)" if value.strip()[-1].isalnum() else ""
    match = re.search(pattern, text, re.IGNORECASE)
    return match[0] if match else None


class LocalFGD:
    def __init__(self, parser=None, lookup=None, *, version=None, mode="fake", reason=None, loader=None):
        self.parser, self.lookup = parser, lookup
        self.version, self.mode, self.reason = version, mode, reason
        self.loader = loader
        self.cache = {}
        self.setup_seconds = 0.0

    def describe(self):
        return dict(mode=self.mode, model_version=self.version, remote_fallback=False,
                    setup_seconds=self.setup_seconds, reason=self.reason)

    def _ensure_loaded(self):
        if self.loader is None:
            return
        start = perf_counter()
        try:
            self.parser, self.lookup, self.version = self.loader()
            self.mode = "real_local"
        except Exception as exc:
            self.mode, self.reason = "unavailable", f"{type(exc).__name__}: {exc}"
        finally:
            self.setup_seconds += perf_counter() - start
            self.loader = None

    def extract(self, text, limit):
        if self.mode in {"off", "unavailable"}:
            status = "fgd_disabled" if self.mode == "off" else "fgd_unavailable"
            return dict(status=status, frames=[], slots=[], errors=[self.reason] if self.reason else [],
                        cached=False, seconds=0.0, truncated_count=0)
        if re.search(r"[\u3400-\u9fff]", text):
            return dict(status="fgd_unsupported_language", frames=[], slots=[], truncated_count=0,
                        errors=["Local FrameNet analysis expects English node text."], cached=False, seconds=0.0)
        self._ensure_loaded()
        if self.mode == "unavailable":
            return self.extract(text, limit)
        key = self.version, text, limit
        if key in self.cache:
            return dict(self.cache[key], cached=True, seconds=0.0)
        start = perf_counter()
        frames, errors, slots = [], [], []
        try:
            frames, slots, errors = self._frames_and_slots(text)
            status = ("fgd_partial" if slots else "fgd_error") if errors else ("fgd_ok" if slots else "fgd_empty")
        except Exception as exc:
            status = "fgd_error"
            errors.append(f"{type(exc).__name__}: {exc}")
        saved = slots if limit is None else slots[:limit]
        result = dict(status=status, frames=frames, slots=saved, errors=errors, cached=False,
                      truncated_count=len(slots) - len(saved), seconds=perf_counter() - start)
        self.cache[key] = result
        return result

    def _frames_and_slots(self, text):
        detections, schemas, errors = {}, {}, []
        for hit in self.parser(text):
            key = hit.name, hit.trigger, hit.offset
            if key not in detections:
                detections[key] = dict(detection=len(detections) + 1, frame=hit.name, trigger=hit.trigger,
                                       offset=hit.offset, values=[])
            detected = detections[key]
            values = getattr(hit, "values", None)
            detected["values_available"] = detected.get("values_available", False) or values is not None
            for role, value in values or ():
                evidence = dict(fe=role, text=value)
                if evidence not in detected["values"]:
                    detected["values"].append(evidence)
            if hit.name not in schemas:
                try:
                    schemas[hit.name] = self.lookup(hit.name) or {}
                except Exception as exc:
                    schemas[hit.name] = {}
                    errors.append(f"{hit.name}: {type(exc).__name__}: {exc}")
        tiers = [defaultdict(list) for _ in range(4)]
        for detected in detections.values():
            frame = detected["frame"]
            trigger, offset = detected["trigger"], detected["offset"]
            anchored = bool(trigger and type(offset) is int and offset >= 0 and text.startswith(trigger, offset))
            observed = defaultdict(list)
            for value in detected["values"]:
                observed[value["fe"].casefold()].append(literal_value(text, value["text"]))
            for fe, (kind, definition) in sorted(schemas[frame].items()):
                tier = kind.casefold()
                if tier not in {"core", "peripheral"}:
                    continue
                raw_values = observed[fe.casefold()]
                unique_values = set(raw_values)
                value = None
                if anchored and len(unique_values) == 1 and None not in unique_values:
                    value = raw_values[0]
                    status = "filled"
                elif anchored and detected["values_available"] and not raw_values:
                    status = "unfilled"
                else:
                    status = "unknown"
                rank = (0 if status == "filled" else 2) + (tier == "peripheral")
                tiers[rank][detected["detection"]].append(dict(
                    detection=detected["detection"], frame=frame, fe=fe, fe_type=tier, fill_status=status,
                    value=value, definition=definition.strip(), source="framenet", model_version=self.version))
        slots = [slot for tier in tiers for group in zip_longest(*tier.values()) for slot in group if slot is not None]
        return list(detections.values()), slots, errors


def configure(config):
    if config.mode == "off":
        return LocalFGD(mode="off")
    if not config.fst_path or not config.nltk_data:
        return LocalFGD(mode="unavailable", reason="Set fgd.fst_path and fgd.nltk_data to local asset directories.")

    def load():
        path = Path(config.fst_path)
        files = {p.name: p.stat().st_size for p in path.iterdir() if p.is_file()}
        if (not {"config.json", "tokenizer_config.json"} <= files.keys()
                or not {"pytorch_model.bin", "model.safetensors"}.intersection(files)
                or not {"spiece.model", "tokenizer.json"}.intersection(files)):
            raise FileNotFoundError("Incomplete local FST weight or tokenizer snapshot.")
        adapter = configured_fgd(config)
        metadata = path / "cfqg_asset.json"
        version = digest({"adapter": adapter.version, "asset_files": files,
                          "asset_metadata": metadata.read_text(encoding="utf-8") if metadata.is_file() else None})
        return adapter.parser, adapter.lookup, version

    return LocalFGD(mode="pending", loader=load)
