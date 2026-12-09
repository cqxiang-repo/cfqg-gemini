import copy
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from .utils import digest, read_json

STAGES = ("initialization", "decomposition", "expansion", "feasibility", "family", "generation")


class ConfigError(ValueError):
    pass


def positive_int(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ConfigError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} integer")


def load_config(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    cfg["_base_dir"] = str(path.parent)
    cfg["_config_path"] = str(path)
    validate(cfg)
    return cfg


def resolve_path(cfg, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(cfg["_base_dir"]) / path


def validate(cfg):
    required = ("api", "model", "dataset", "search", "decomposition", "feasibility", "family", "generation", "llm_sampling", "logging", "output", "random_seed", "registry_path", "prompts_path", "target_language", "candidates", "pricing")
    for key in required:
        if key not in cfg:
            raise ConfigError(f"Missing configuration section: {key}")
    try:
        search = cfg["search"]
        for key in ("max_expansion_calls", "max_atomic_depth"):
            positive_int(search[key], f"search.{key}")
        if search["max_expansion_calls"] > 12 or search["max_atomic_depth"] > 2:
            raise ConfigError("V1 budgets: max_expansion_calls <= 12 and max_atomic_depth <= 2")
        expected = {"targets_per_expansion": 1, "max_attempts_per_action": 1,
                    "action_sampling": "uniform_over_legal_actions", "semantic_node_merge": False, "online_feasibility": False}
        for key, value in expected.items():
            if search.get(key) != value:
                raise ConfigError(f"Frozen V1 setting: search.{key} must equal {value}")
        for step in search["checkpoints"]:
            positive_int(step, "checkpoint step", allow_zero=True)
        decomp = cfg["decomposition"]
        positive_int(decomp["max_calls_per_claim"], "decomposition.max_calls_per_claim", True)
        if decomp["max_calls_per_claim"] > 16 or decomp["max_calls_per_node"] != 1 or decomp["process_on_admission"] is not True:
            raise ConfigError("V1 decomposition requires <=16 calls, one per node, process_on_admission=true")
        positive_int(cfg["feasibility"]["batch_size"], "feasibility.batch_size")
        positive_int(cfg["family"]["max_input_characters"], "family.max_input_characters")
        positive_int(cfg["generation"]["target_k"], "generation.target_k")
        positive_int(cfg["dataset"]["sample_size"], "dataset.sample_size")
        for seed in (cfg["random_seed"], cfg["dataset"]["sampling_seed"]):
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ConfigError("Random seeds must be integers")
        if cfg["generation"]["max_format_retries"] != 0 or cfg["api"]["max_transport_retries"] != 0:
            raise ConfigError("V1 uses no hidden format/transport retries; rerun failed claims explicitly")
        frozen_true = [("feasibility", "checkable_aspect_required"), ("feasibility", "compute_valid_in_program"),
                       ("family", "require_exactly_one_group_per_valid_candidate"),
                       ("generation", "cover_distinct_families_first"), ("generation", "reuse_family_if_needed"),
                       ("generation", "previous_premises_context_if_reusing"), ("logging", "replayable_event_log")]
        for section, key in frozen_true:
            if cfg[section].get(key) is not True:
                raise ConfigError(f"Frozen V1 setting: {section}.{key}=true")
        if cfg["family"]["clustering"] != "global_after_search":
            raise ConfigError("family.clustering must be global_after_search")
        for stage in STAGES:
            if not isinstance(cfg["model"][stage], str) or not cfg["model"][stage].strip():
                raise ConfigError(f"model.{stage} must be a model ID")
            temp = cfg["llm_sampling"][f"{stage}_temperature"]
            if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0:
                raise ConfigError(f"Invalid temperature for {stage}")
            positive_int(cfg["llm_sampling"]["max_output_tokens"][stage], f"{stage} output token limit")
        api = cfg["api"]
        if api["token_limit_field"] not in ("max_tokens", "max_completion_tokens", "none"):
            raise ConfigError("api.token_limit_field must be max_tokens, max_completion_tokens, or none")
        if not isinstance(api["timeout_seconds"], (int, float)) or not 0 < api["timeout_seconds"] <= 3600:
            raise ConfigError("api.timeout_seconds must be between 0 and 3600")
        if set(api["extra_body"]) & {"model", "messages", "stream", "temperature", "max_tokens", "max_completion_tokens"}:
            raise ConfigError("extra_body may not override model/messages/stream/temperature/token limits")
        if any(k.lower() in ("authorization", "content-type", "host") for k in api["extra_headers"]):
            raise ConfigError("extra_headers may not override Authorization, Content-Type, or Host")
        for key in ("input_per_million", "output_per_million"):
            if not isinstance(cfg["pricing"][key], (int, float)) or cfg["pricing"][key] < 0:
                raise ConfigError(f"pricing.{key} must be nonnegative")
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"Incomplete/invalid configuration: {exc}") from exc


def api_settings(cfg, require_key=True):
    api = copy.deepcopy(cfg["api"])
    api["api_key"] = os.environ.get(api.get("api_key_env", "")) or api.get("api_key", "")
    api["base_url"] = os.environ.get(api.get("base_url_env", "")) or api["base_url"]
    parsed = urlsplit(api["base_url"])
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ConfigError("api.base_url must be an HTTP(S) base URL without credentials/query/fragment")
    if parsed.scheme != "https" and not api.get("allow_insecure_http"):
        raise ConfigError("Use HTTPS, or explicitly enable api.allow_insecure_http for a local endpoint")
    if require_key and (not api["api_key"] or api["api_key"].startswith("SET_")):
        raise ConfigError("Fill api.api_key in config.json or set the CFQG_API_KEY environment variable")
    if require_key:
        for stage in STAGES:
            if cfg["model"][stage].startswith("SET_"):
                raise ConfigError(f"Fill model.{stage} in config.json")
    return api


def redact_config(cfg):
    result = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
    result["api"]["api_key"] = "[REDACTED]"
    result["api"]["extra_headers"] = {k: "[REDACTED]" for k in cfg["api"]["extra_headers"]}
    # Provider-specific body values can contain tokens; these keys are never logged.
    def redact(obj):
        if isinstance(obj, dict):
            return {k: "[REDACTED]" if any(s in k.lower() for s in ("key", "token", "secret", "password", "authorization")) else redact(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [redact(x) for x in obj]
        return obj
    result["api"]["extra_body"] = redact(result["api"]["extra_body"])
    return result


def config_hash(cfg):
    return digest(redact_config(cfg))
