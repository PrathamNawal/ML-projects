---
name: repo-story-docs
description: Turn a GitHub repository (with one project or many) into a portfolio-style blog and documentation site that hiring managers, recruiters, newcomers and AI assistants can read, with a product story and, for agentic projects, an agent design page with an executive-ready architecture diagram. Use this whenever someone wants to write up, document, showcase, blog about or publish the work in a repository or GitHub profile, asks for a case study, project page, portfolio, architecture diagram or agent harness write-up, or says "do the same for my other repo", even if they never say "documentation".
---

# Repository story docs

Turn the code in a repository into pages a busy person understands and trusts. The reader is deciding whether the owner makes good decisions, so the writing must **show the proof, say it plainly and admit what did not work**.

## Three readers, three depths

| Reader | Time | What they get |
|---|---|---|
| Recruiter or newcomer | 30 seconds | Home page: who, what, three results |
| Hiring manager or executive | 3 to 4 minutes | Product story per flagship project |
| Engineer or curious reader | 7 minutes or more | Agent design page per agentic project |

## Workflow

Work across the whole repository in one pass. Do not stop after each project for approval; collect questions and ask them together.

1. **Scan.** Run `python3 scripts/scan_repo.py <repo>` to list candidate projects, then read each one: code, config, tests, results, design logs, commit history and result branches. READMEs can be stale, so where a README and the code or records disagree, trust the records and say so to the owner.
2. **Sort.** Tier each project: *flagship* (its own pages), *supporting* (a short entry or one shared page), or *leave out* (forks, templates, starter apps, near-empty folders). Check that old projects are really the owner's work.
3. **Record evidence.** Before writing, note for every number and claim where it comes from. See `references/evidence.md`.
4. **Plan, briefly.** Show the owner: positioning line, project tiers, pages per project, and the writing rules you will follow. Keep it high level. If they have already approved a voice or plan, follow it and skip this.
5. **Write.** Product story first (`references/product-story.md`). If the project has an agent, an LLM loop or tools a model calls, add an agent design page (`references/agent-design.md`). Voice and layout rules are in `references/writing.md`.
6. **Draw.** Follow `references/diagrams.md`. One architecture diagram per agentic project.
7. **Build and check.** Start from `assets/site/`. See `references/site.md`.
8. **Report.** Show screenshots and list, in one batch: claims you inferred and need confirmed, facts only the owner knows, and anything you left out and why.

## Rules that protect the owner

These matter because the owner will have to defend every line in an interview.

- **No invented facts.** No number, result, job title, employer or experience that you cannot point to. If the owner mentions experience that nothing records, ask where and when before writing it.
- **Separate record from reconstruction.** A reason written as "I chose X because" must come from the owner or a record. If you inferred it, list it for confirmation.
- **Never claim a comparison that was not run.** Untested models, reasoning levels or multi-agent designs go in "Experiments I would run next".
- **Be exact about who did what.** Where an AI assistant wrote the code, "I decided" and "it was built with" are different claims.
- **Keep private things private.** Nothing from private repositories, employer-internal figures, keys or personal details without the owner's approval.
- **Do not publish** (GitHub Pages, a public site, a public branch of private material) unless asked.

## Working with feedback

- Keep what the owner approved. Add new depth as a sibling page or section instead of rewriting it.
- When asked to make something simpler, first remove noise: extra colours, repeated boxes, long labels. Remove content only after showing what would go; owners often prefer the fuller version once it is calm and clear.
- When the owner sends reference designs, name the specific practices you take from them.

## Many projects with several agents

When asked to use several agents: first build the shared site and agree the page set yourself. Give one writer per flagship its own repository copy and its own output files; writers never edit shared files or commit. Each keeps an evidence ledger. Then have fresh agents, not the writers, fact-check each page against its ledger and source, and review it against this skill. Run `scripts/verify_skill.py` and `scripts/check_site.cjs` on the merged site. Write the home page last, yourself.
