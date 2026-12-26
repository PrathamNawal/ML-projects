# Gathering evidence

Keep a working note (outside the site) with one row per claim: claim, source (file, line, run, commit, date), and status.

Status is one of:
- **Recorded**: in code, config, results or a log. Safe to publish.
- **Stated by the owner**: from their profile or their own words. Public use of employer figures needs their yes.
- **Inferred**: your reconstruction. Ask.
- **Unverified**: live links and demos you have not opened. Say so, or leave them out.

## Where to look
- Results: eval outputs, metrics files, history or results branches (shallow clones hide them).
- Decisions: design logs, `CLAUDE.md` or similar, commit messages, config comments.
- Behaviour: transcripts and traces. One real failure, replayed, is the strongest material you can find.
- Tests: run the offline ones and report what actually happened.

## Checks that catch real mistakes
- Was a bad run caused by the system, or by a rate limit or crash? Do not report infrastructure failures as model results.
- Does the reply claim something the tool result did not say? Scorecards often miss this.
- Does a "rule" live somewhere the agent never reads?
