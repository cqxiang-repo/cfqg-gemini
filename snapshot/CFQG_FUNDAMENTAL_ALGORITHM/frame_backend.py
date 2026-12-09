"""Shared local FST and FrameNet adapters for CFQG."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import shutil


@dataclass(frozen=True)
class Instance:
    name: str
    trigger: str | None
    offset: int | None
    values: tuple[tuple[str, str], ...]


class FSTParser:
    def __init__(self, model_path, device):
        from frame_semantic_transformer import FrameSemanticTransformer

        model_path = Path(model_path).resolve()
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(f"Install the local FST snapshot: {model_path}")
        gpu = False if device == "cpu" else int(device.partition(":")[2] or "0")
        if os.name == "nt" and not str(model_path).isascii():
            # SentencePiece's native filename loader can reject Unicode paths on Windows.
            # Hard-link an ASCII alias for the initial load without changing the asset store.
            with TemporaryDirectory(prefix="cfqg-fst-") as temporary:
                staging = Path(temporary)
                if not str(staging).isascii():
                    raise OSError("FST needs an ASCII-only model path or TEMP path on this Windows host")
                for asset in model_path.iterdir():
                    if not asset.is_file():
                        continue
                    alias = staging / asset.name
                    try:
                        os.link(asset, alias)
                    except OSError:
                        shutil.copyfile(asset, alias)
                self.model = FrameSemanticTransformer(str(staging), use_gpu=gpu)
                self.model.setup()
        else:
            self.model = FrameSemanticTransformer(str(model_path), use_gpu=gpu)
            self.model.setup()
        self.model.model.eval().requires_grad_(False)

    def __call__(self, text):
        import torch

        with torch.inference_mode():
            result = self.model.detect_frames(text)
        frames = []
        for frame in result.frames:
            offset = frame.trigger_location
            match = re.match(r"\w+(?:[-']\w+)*", text[offset:]) if 0 <= offset < len(text) else None
            frames.append(Instance(frame.name, match[0] if match else None, offset,
                                   tuple((fe.name, fe.text) for fe in frame.frame_elements)))
        return frames


class FrameNetLookup:
    def __init__(self, reader=None):
        if reader is None:
            from nltk.corpus import framenet
            framenet.ensure_loaded()
            reader = framenet
        self.reader = reader

    def __call__(self, name):
        # FrameNet contains names such as Co-association. Keep the lookup literal.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise LookupError(f"Invalid FrameNet name: {name}")
        frame = self.reader.frame_by_name(name)
        return {role: (fe.coreType, fe.definition) for role, fe in frame.FE.items()}
