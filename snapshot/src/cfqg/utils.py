import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .schema import plain


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    payload = json.dumps(plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize(text):
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().casefold()


def has_span(text, mention):
    """Require a contiguous span, with word boundaries for Latin words."""
    text, mention = normalize(text), normalize(mention)
    if not mention:
        return False
    left = r"(?<![a-z0-9_])" if re.match(r"[a-z0-9_]", mention) else ""
    right = r"(?![a-z0-9_])" if re.search(r"[a-z0-9_]$", mention) else ""
    return re.search(left + re.escape(mention) + right, text) is not None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(plain(x), ensure_ascii=False) + "\n" for x in records), encoding="utf-8")


def safe_slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value))[:80] or "claim"
