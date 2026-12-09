import csv
import json
from pathlib import Path

from .utils import write_json, write_jsonl


def read_jsonl_if_exists(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()] if path.exists() else []


def write_batch_reports(directory, entries, mock=False):
    directory = Path(directory)
    rows, challenges = [], []
    for entry in entries:
        manifest = entry["manifest"]
        attempt_dir = directory / entry["attempt_path"]
        candidate_index = {c["id"]: c for c in read_jsonl_if_exists(attempt_dir / "candidates.jsonl")}
        evaluation_index = {e["candidate_id"]: e for e in read_jsonl_if_exists(attempt_dir / "feasibility.jsonl")}
        for challenge in read_jsonl_if_exists(attempt_dir / "challenges.jsonl"):
            candidate = candidate_index.get(challenge["candidate_id"], {})
            evaluation = evaluation_index.get(challenge["candidate_id"], {})
            row = {"claim_id": manifest["claim_id"], "claim": manifest["original_claim"], "mock": mock,
                   "family_id": challenge["family_id"], "candidate_id": challenge["candidate_id"],
                   "candidate": candidate.get("text", ""), "discovery_path": candidate.get("discovery_path", []),
                   "checkable_aspect": evaluation.get("checkable_aspect", ""), **challenge, "attempt_path": entry["attempt_path"]}
            challenges.append(row)
            rows.append({**row, "warnings": "; ".join(challenge["warnings"]), "discovery_path": json.dumps(row["discovery_path"], ensure_ascii=False)})
    write_jsonl(directory / "all_challenges.jsonl", challenges)
    columns = ["claim_id", "claim", "mock", "family_id", "candidate_id", "variant_index", "candidate", "discovery_path", "checkable_aspect", "false_premise", "question", "generation_status", "warnings", "error", "call_id", "attempt_path"]
    with (directory / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Keep untrusted claim/model strings as text when this report is opened in Excel.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for k, v in row.items()})
    statuses = {}
    for entry in entries:
        status = entry["manifest"]["status"]
        statuses[status] = statuses.get(status, 0) + 1
    summary = {"mock": mock, "claims_processed": len(entries), "statuses": statuses,
               "successful_challenges": sum(c["generation_status"] == "success" for c in challenges),
               "latest_attempt_totals": {}, "cost_note": "Latest attempts only. Earlier failed/retried attempt costs remain in batch_manifest.json/history."}
    for key in ("calls", "failed_calls", "input_tokens", "output_tokens", "total_tokens", "usage_missing_calls", "latency_seconds"):
        summary["latest_attempt_totals"][key] = sum(e["manifest"].get("totals", {}).get(key, 0) for e in entries)
    estimates = [e["manifest"].get("totals", {}).get("estimated_cost") for e in entries]
    summary["latest_attempt_totals"]["estimated_cost"] = sum(x for x in estimates if x is not None) if any(x is not None for x in estimates) else None
    write_json(directory / "summary.json", summary)
    lines = ["# CFQG 运行结果", "", "模式：" + ("MOCK 模拟测试，输出仅用于检查程序。" if mock else "真实 API"), "",
             f"已处理 claim：{len(entries)}；成功生成挑战：{summary['successful_challenges']}。", "",
             "费用和实际调用量见 summary.json；每条 claim 的完整来源见对应 attempt 目录。", ""]
    for entry in entries:
        manifest = entry["manifest"]
        lines += [f"## {manifest['claim_id']}", "", manifest["original_claim"], "", f"状态：{manifest['status']}", ""]
        if manifest.get("error"):
            lines += [f"错误：{manifest['error']}", ""]
        for row in challenges:
            if row["claim_id"] == manifest["claim_id"]:
                lines += [f"- 来源：{row['family_id']} / {row['candidate_id']} / variant {row['variant_index']}",
                          f"- 候选：{row['candidate']}", f"- 检验方向：{row['checkable_aspect']}",
                          f"- 预设：{row['false_premise']}", f"- B 的话：{row['question']}",
                          f"- 生成状态：{row['generation_status']}", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
