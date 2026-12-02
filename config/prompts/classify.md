# Classify prompt — optional LLM fallback

This prompt is the optional fallback classifier for ambiguous questions. The
deterministic rules in `src/guardrails/intent.py` run first; this classifier is
never required for retrieval or generation to work.

Classify the user question. Do **not** answer it.

## Rules

1. Use only the corpus intents: `expense_ratio`, `exit_load`, `minimum_sip`,
   `elss_lock_in`, `riskometer`, `benchmark`, `statement_download`,
   `amc_overview`.
2. Detect advice / opinion requests separately (`advice: true`).
3. Detect performance / returns requests separately (`performance: true`).
4. Detect questions about another AMC or scheme outside the corpus
   (`out_of_scope: true`).
5. Never invent a scheme name that is not one of the five corpus pages.
6. Output JSON only.

## Output JSON shape

```json
{
  "intent": "expense_ratio",
  "scheme": "HDFC Flexi Cap Fund Direct Growth",
  "advice": false,
  "performance": false,
  "out_of_scope": false
}
```
