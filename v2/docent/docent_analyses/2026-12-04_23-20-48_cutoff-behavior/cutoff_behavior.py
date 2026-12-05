"""Why do OPSE-trained answers run out of budget? Phase 1: summarize 40 cut-off answers, propose behaviour clusters."""
from docent import Docent

client = Docent()
COLLECTION = "c2d597ad-acc1-4715-b3b7-d51688a96d0a"
client.plan_name = "OPSE cut-off answers: what fills the token budget"
MODEL = "openai/gpt-5.6-sol"

client.plan_markdown(
    "What the trained models are doing when they run out of tokens",
    """## Behavior
After two rounds of OPSE self-distillation, Ministral 3 8B answers competition math (AIME, HMMT, AMC) more accurately
but much longer: 30% of v2's and 17% of v3's answers hit the 16k-token limit (base: 2%), and a cut-off answer is almost
never correct. Answers that finish are right 59-66% of the time. So the length is what costs accuracy. We want to know
what fills those tokens: productive but slow work, re-verifying results that were already right, restarting with new
approaches, circular back-and-forth, or degenerate repetition.

## Measurement
We draw a reproducible random sample of 20 cut-off answers from v2 round 2 and 20 from v3 round 2 (v3's teacher was
asked for concise solutions; v2's was not). A judge model reads each full answer and describes where the token budget
went, citing passages. A second step reads all 40 descriptions and proposes a small set of distinct behaviour categories,
which a later phase will use to classify every cut-off answer and compare v2 with v3.
""",
)

sample = client.query(
    COLLECTION,
    """
    -- 20 cut-off answers per trained model, reproducible (hash of transcript id with a fixed seed)
    SELECT transcript, model, bench, problem_idx, answer_chars FROM (
      SELECT t.id AS transcript, ar.metadata_json->>'model' AS model, ar.metadata_json->>'bench' AS bench,
             ar.metadata_json->>'problem_idx' AS problem_idx, ar.metadata_json->>'answer_chars' AS answer_chars,
             ROW_NUMBER() OVER (PARTITION BY ar.metadata_json->>'model' ORDER BY md5(CONCAT(t.id, 'opse17'))) AS rk
      FROM transcripts t JOIN agent_runs ar ON ar.id = t.agent_run_id
      WHERE ar.metadata_json->>'truncated' = 'true' AND ar.metadata_json->>'model' IN ('v2_r2', 'v3_r2')
    ) AS s WHERE rk <= 20 ORDER BY model, transcript
    """,
    name="Sample 20 cut-off answers each from v2 and v3 (round 2)",
)

describe = client.read(
    prompt_template=[
        sample.transcript.as_type("transcript"),
        """
This is a language model's answer to a competition math problem. The answer was CUT OFF because it hit a 16,000-token
limit before giving a final answer, so it ends mid-stream. Describe where the token budget went:
1. Roughly how far into the answer did the model have a correct-looking approach or a candidate final answer, if ever?
2. What did it spend the remaining tokens on? Be concrete: e.g. re-deriving an already-found result, checking small
   cases, switching methods, second-guessing a correct step, long case enumeration, arithmetic slips and repairs,
   repeated identical text.
3. What was it doing in the final stretch right before the cut-off?
Cite the passages that show each point. Keep it to one short paragraph.
""",
    ],
    model=MODEL,
    name="Describe where each cut-off answer spent its tokens",
)

descriptions = client.query(
    COLLECTION,
    f"SELECT array_agg(rr.id ORDER BY rr.id) AS descriptions FROM reading_results rr "
    f"JOIN reading_result_links rrl ON rrl.result_id = rr.id WHERE rrl.reading_id = '{describe}'",
    name="Collect the 40 descriptions",
)

propose = client.read(
    prompt_template=[
        "Below are descriptions of how 40 cut-off math answers used their 16k-token budget.\n",
        descriptions.descriptions.as_type("reading_result", is_list=True),
        """
Propose 4-7 mutually exclusive categories for the MAIN way an answer used up its budget (the behaviour that consumed
the most tokens). Each category needs a short snake_case name, a one-sentence description, and a rule for telling it
apart from its nearest neighbour. Ground every category in the descriptions; do not invent categories nobody showed.
""",
    ],
    model=MODEL,
    output_schema={
        "type": "object",
        "properties": {
            "categories": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "distinguish_from_neighbour": {"type": "string"},
                    },
                    "required": ["name", "description", "distinguish_from_neighbour"],
                },
            },
        },
        "required": ["categories"],
    },
    name="Propose categories for how cut-off answers use their budget",
)

cats = propose.results[0].output["categories"]
for c in cats:
    print(f"- {c['name']}: {c['description']}  | vs neighbour: {c['distinguish_from_neighbour']}")

# ---------------- Phase 2: classify every cut-off v2/v3 answer, then compare the two models ----------------
from docent.data_models.context_config import AgentRunContextConfig
from docent.data_models.metadata_util import GlobFilter

cat_names = [c["name"] for c in cats]
cat_text = "\n".join(f"- {c['name']}: {c['description']} ({c['distinguish_from_neighbour']})" for c in cats)

all_cut = client.query(
    COLLECTION,
    """
    SELECT agent_runs.id AS run, agent_runs.metadata_json->>'model' AS model, agent_runs.metadata_json->>'bench' AS bench,
           agent_runs.metadata_json->>'truncated' AS truncated
    FROM agent_runs
    WHERE agent_runs.metadata_json->>'truncated' = 'true' AND agent_runs.metadata_json->>'model' IN ('v2_r2', 'v3_r2')
    ORDER BY agent_runs.id
    """,
    name="All cut-off answers from v2 and v3 (round 2)",
)

classify = client.read(
    prompt_template=[
        all_cut.run.as_type("agent_run"),
        f"""
This is a language model's answer to a competition math problem. It was CUT OFF at a 16,000-token limit before giving
a final answer. The metadata shows the correct final answer (gold_answer); do not reveal anything else from it.

Decide two things:
1. reached_gold_before_cutoff: did the answer, at any point, state or compute the correct final answer (gold_answer)
   as its candidate result, even if it then kept going? "yes" if it did, "no" if it never did.
2. main_budget_use: which ONE category below consumed the most tokens?
{cat_text}

Write the reasoning first, citing the passages that show the behaviour and (if any) where the gold answer appeared.
""",
    ],
    context_configs={"run": AgentRunContextConfig(agent_run_metadata=GlobFilter(include=("gold_answer",)))},
    model=MODEL,
    output_schema={
        "type": "object",
        "properties": {
            "reasoning": {"type": "string", "citations": True},
            "reached_gold_before_cutoff": {"type": "string", "enum": ["yes", "no"]},
            "main_budget_use": {"type": "string", "enum": cat_names},
        },
        "required": ["reasoning", "reached_gold_before_cutoff", "main_budget_use"],
    },
    name="Classify how each cut-off answer used its budget, and whether it had the right answer",
)

RESULTS = f"""
      SELECT ar.metadata_json->>'model' AS model, rr.output->>'main_budget_use' AS main_budget_use,
             rr.output->>'reached_gold_before_cutoff' AS reached_gold
      FROM reading_results rr JOIN reading_result_links rrl ON rrl.result_id = rr.id
      JOIN agent_runs ar ON ar.id = rr.arguments_dict->'run'->>'id'
      WHERE rrl.reading_id = '{classify}' AND rr.output IS NOT NULL AND (rr.error IS NULL OR rr.error::text = 'null')
"""
client.query(
    COLLECTION,
    f"SELECT model, main_budget_use, COUNT(model) AS cutoff_answers FROM ({RESULTS}) AS s "
    "GROUP BY model, main_budget_use ORDER BY model, cutoff_answers DESC",
    name="How v2 and v3 cut-off answers spend their budget (count per model)",
)
client.query(
    COLLECTION,
    f"SELECT model, reached_gold, COUNT(model) AS cutoff_answers FROM ({RESULTS}) AS s "
    "GROUP BY model, reached_gold ORDER BY model, reached_gold",
    name="Cut-off answers that had already reached the correct answer (per model)",
)
