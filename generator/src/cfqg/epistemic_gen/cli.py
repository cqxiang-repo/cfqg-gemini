import argparse
import os
import sys
from pathlib import Path

from .chat_completions import ChatCompletionsClient
from .gemini import GeminiClient
from .generator import EpistemicGenerator
from .schema import GeneratorConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CFQG challenge cards as UTF-8 JSON")
    parser.add_argument("claim", help="A's claim to B")
    parser.add_argument("--context", default="", help="Known context, including any established access by B")
    parser.add_argument("--provider", choices=("qwen", "gemini"), default="qwen", help="LLM provider (default: qwen)")
    parser.add_argument("--llm-config", type=Path, help="Qwen configuration (default: ./llm.config.json)")
    parser.add_argument("--model", help="Override the configured model ID")
    parser.add_argument("--config", type=Path, help="JSON file with GeneratorConfig overrides")
    args = parser.parse_args(argv)

    try:
        config = GeneratorConfig.model_validate_json(args.config.read_bytes()) if args.config else GeneratorConfig()
        if args.provider == "qwen":
            client = ChatCompletionsClient(args.llm_config or Path("llm.config.json"), model=args.model)
        else:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
            client = GeminiClient(api_key, args.model or os.environ.get("GEMINI_MODEL", ""))
        result = EpistemicGenerator(client, config).generate(args.claim, args.context)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    output = result.model_dump_json(indent=2) + "\n"
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(output)
    else:
        stream.write(output.encode("utf-8"))

    failed = result.status == "no_valid_candidate" and "ERR_LLM_CALL" in result.diagnostics["dead_reason_counts"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
