"""Copy the cut-off behaviour judge's outputs onto each answer's metadata so Docent's chart section can use them.
Fields: cutoff_behaviour (judge category | "finished" | "not_judged"), cutoff_reached_correct ("yes" | "no" | "n/a")."""
from concurrent.futures import ThreadPoolExecutor
from docent import Docent

C = "c2d597ad-acc1-4715-b3b7-d51688a96d0a"
client = Docent()
judged = client.execute_dql(C, """
  SELECT rr.arguments_dict->'run'->>'id' AS run_id, rr.output->>'main_budget_use' AS behaviour,
         rr.output->>'reached_gold_before_cutoff' AS reached
  FROM reading_results rr WHERE rr.output->>'main_budget_use' IS NOT NULL""")
runs = client.execute_dql(C, "SELECT agent_runs.id AS id, agent_runs.metadata_json->>'truncated' AS truncated FROM agent_runs")
def rows(res):
    cols = res["columns"]; return [dict(zip(cols, r)) for r in res["rows"]]
j = {r["run_id"]: r for r in rows(judged)}
updates = {}
for r in rows(runs):
    if r["id"] in j:
        updates[r["id"]] = {"cutoff_behaviour": j[r["id"]]["behaviour"], "cutoff_reached_correct": j[r["id"]]["reached"]}
    elif r["truncated"] == "true":
        updates[r["id"]] = {"cutoff_behaviour": "not_judged", "cutoff_reached_correct": "n/a"}
    else:
        updates[r["id"]] = {"cutoff_behaviour": "finished", "cutoff_reached_correct": "n/a"}
print(len(j), "judged,", len(updates), "runs to update")
with ThreadPoolExecutor(16) as ex:
    list(ex.map(lambda kv: client.update_agent_run_metadata(C, kv[0], kv[1]), updates.items()))
print("done")
