"""Recompute the README's October comparison from recorded, labelled decisions."""
import json
from pathlib import Path

from scripts.eval_summary import summarise
from scripts.verify_trace import verify

ROOT = Path(__file__).resolve().parents[2]


def test_readme_tracks_the_sixteen_audited_discovery_verdicts():
    replays = ROOT / "data" / "replays"
    manifest = json.loads((replays / "manifest.json").read_text(encoding="utf-8"))
    labels = json.loads((ROOT / "data/eval/gate1_labels.json").read_text(encoding="utf-8"))
    audited = {case["repo_id"] for case in labels["cases"] if case.get("audit")}
    results = {}
    for row in manifest["replays"]:
        if row["trace_class"] != "RECORDED":
            continue
        path = replays / row["id"]
        record = json.loads((path / "record.json").read_text(encoding="utf-8"))
        repo = record["repo_id"]
        run = record["recorded_run"]
        if repo not in audited or not run["run_id"].startswith("judge-20261026"):
            continue
        assert repo not in results
        trace = path / "trace.jsonl"
        ok, detail = verify(trace, expected_run_hash=run["run_hash"])
        assert ok, detail
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        event, = [e for e in events if e["action"] == "DISCOVERY_FILTER"]
        assert json.loads(event["input_summary"])["repo_id"] == repo
        output = json.loads(event["output_summary"])
        assert output["verdict"] == record["verdict"]["verdict"]
        results[repo] = {"repo_id": repo, "verdict": output["verdict"], "reason": output["reason"]}

    assert results.keys() == audited and len(audited) == 16
    summary = summarise({"results": list(results.values())}, labels)
    assert not summary["not_judged"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for label, count, total in (
        ("Verdict within the human label's acceptable set", summary["agreed"], summary["judged"]),
        ("False passes among required rejections", len(summary["false_pass"]), summary["should_refuse_judged"]),
        ("Over-refusals among remaining cases", len(summary["over_refusal"]), summary["should_not_refuse_judged"]),
    ):
        assert f"| {label} | {count}/{total} |" in readme
