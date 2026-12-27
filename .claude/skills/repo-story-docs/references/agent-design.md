# Agent design page

A sibling of the product story, linked by the `views` switcher, so a quick reader is not buried and an engineer has a direct link. It should read like a senior agentic AI product manager explaining choices: what was picked, what was rejected, what it cost, what would change the decision.

1. **One governing rule** for the design, in a sentence.
2. **Architecture diagram** (see `diagrams.md`) and a table: layer, choice, main reason.
3. **One agent or several**, and the test that would justify splitting.
4. **Framework:** why this one, what it hides, how you keep control of what reaches the model.
5. **Model and reasoning:** what was gained and given up, limits (cost, rate, context), and whether settings were ever compared.
6. **The harness**, in tabs: instructions (verbatim), tools, memory (short and long term, who may write it), settings.
7. **Guardrails, and where they are weak.** Say which rules belong in code rather than instructions.
8. **How a change earns its place:** evals, hidden cases, keep or reject rule, cost budget.
9. **What changed, step by step:** dated table from the logs and commits.
10. **Experiments I would run next:** question, the one thing changed, how to decide. State that none have run.
11. **Check it yourself.**

If a topic was never decided (no comparison, no memory design), say so and turn it into an experiment. An honest gap reads as judgement; an invented rationale collapses at the first follow-up question.
