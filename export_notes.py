"""Export the agent's latest decision summaries for the Trading Agent app (read-only on the journal)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []
for line in open(HERE / "state" / "journal.jsonl"):
    try:
        e = json.loads(line)
    except ValueError:
        continue
    if e.get("type") != "cycle" or e.get("phase") != "decide" or not e.get("summary"):
        continue
    orders = [c for c in e.get("calls", []) if c.get("kind") == "order"]
    rows.append({"time": e["time"], "mode": e.get("mode", ""), "orders": len(orders), "summary": e["summary"][:6000]})
out = HERE / "state" / "app" / "agent_notes.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump({"rows": rows[-8:][::-1],
           "meta": [{"label": "Made from", "value": "state/journal.jsonl (the agent's decision summaries)"}]}, open(out, "w"))
print(f"wrote {len(rows[-8:])} notes to {out}")
