from pathlib import Path

from .config import STAGES
from .utils import digest


class PromptLibrary:
    def __init__(self, directory):
        self.templates = {}
        for stage in STAGES:
            self.templates[stage] = {kind: (Path(directory) / f"{stage}_{kind}.txt").read_text(encoding="utf-8-sig").strip() for kind in ("system", "user")}
        self.versions = {stage: digest(templates) for stage, templates in self.templates.items()}

    def render(self, stage, **values):
        templates = self.templates[stage]
        # Replace template tokens before inserting values; braces inside a claim are data.
        user = templates["user"].format_map(values)
        return templates["system"], user
