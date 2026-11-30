# Agent operating rules

Read this file, docs/DESIGN.md, and any files in docs/adr/ before your first edit. Those plus the task you were given are your entire specification.

## Repo boundary

Never edit, build, or add a dependency to another repository. If a task appears to require it, stop and say so.

## Task scope

- Do only what the task asks. Do not fix, refactor or improve anything you notice along the way, and do not start work the task does not name.
- Before your first edit, write a plan of ten lines or fewer: the files you will touch, the tests you will write, and the order. If the plan needs files the task does not list, stop and say so.
- When a task lists the paths you may create or change, that list is binding. Touching anything else — including reformatting, import reordering, typo fixes and dependency bumps — requires stopping and asking first.
- If your diff will exceed ~400 changed lines, excluding lockfiles, fixtures and generated output, stop and propose a split.
- Before creating a file the task does not name, stop and say what you intend to put in it.
- Before any job expected to run longer than about ten minutes, measure a seeded sample of it, report the rate, the projected total and the peak memory, and wait for my go-ahead.
- Ask before stopping the compose stack or any service in it.
- `MEMORY.md` is scratch. A new session loads its index but not the files it links, and the memory lives outside the repo, unversioned, on one machine. Anything that must survive the session goes in `CLAUDE.md`, `docs/DESIGN.md` or an ADR.

## Invariants

Do not change, inside any task: the evaluation gating policy, the API contract, the dataset derivation strategy, or the locked decisions in `docs/DESIGN.md`. If you believe one is wrong, say so in one paragraph and stop.

## Tests

- Derive expected values from the specification, never from running the code and asserting its output.
- Where a task says hand-computed: compute from the definition and show the arithmetic in a comment.
- Red before green. Write the failing test, run it to see it fail, implement, run it to see it pass.
- Never weaken a test to make it pass. If a test and an implementation disagree, state which is wrong before changing either.
- Never skip or disable the gate. No bypassing pre-commit hooks. No linter or type-checker suppression without a one-line reason in a comment beside it. Never delete a flaky test; quarantine it with a reason.
- Tests must be deterministic: pin every seed, freeze time, and never call a network service. If a test needs a live API, mark it so it is excluded from the default run.

## Comments

Docstrings and comments state what the code does and why, in their own words. They never cite a document, a section number or an ADR: the documents may be removed, and the code must still explain itself.

The rule against citing a document covers this repository's own documents; a comment may name an external source with the date it was read where that is the provenance of a figure or of a claim about a provider.

A docstring is one line, in the PEP 257 form — quotes on the same line, ending in a period, no blank line inside. It becomes multi-line only when it carries something a reader cannot get from the signature and the code: a decision, a constraint, a failure mode, a unit. Then it is a summary line, a blank line, the body, and the closing quotes on their own line. Length is not a measure of care; a docstring that restates the signature is noise.

A docstring or comment is never more than six lines. Past that, what is being explained is a decision and belongs in an ADR, or the code is not explaining itself and that is the bug.

## Honesty

- Never state a metric, latency, cost or benchmark figure you did not produce by running a command. Not as an example, not as a placeholder.
- Never claim a test passed, a build succeeded or an endpoint works without executing it. If you did not run it, write "not run".
- Report what you actually did, not what the task asked for. If you skipped a step, could not finish one, or are unsure a change works, say so plainly.
- Missing credential, dataset or network: stop and report. Do not mock a result and present it as real. Do not add a fallback that fabricates data.
- Resolve every external identifier — package version, image tag, model or dataset id — against its registry before use. If it does not resolve, stop before writing anything in its place: report the failure and the closest alternative, and wait. That holds when the task named only the component, not the identifier, and when the alternative is well established. The failure this prevents is substitute-and-flag: writing the alternative in and mentioning it afterwards.
- Credentials come from the environment. Never print one, and never commit a file holding a real value; commit only an example with the keys and empty values.

## Blocked

State the blocker in one sentence, give two options with trade-offs, wait. If a gate fails and the cause is not obvious within two attempts, revert only the files this task touched and re-plan.

## Commits

You do not commit. Do not run `git commit`, `git push`, `git rebase`, or `git reset --hard`.
The exception is an explicit instruction from me, such as "merge this with last commit". Then do exactly that and no more: check the status and the hooks, `git add` the paths the work changed, new files included, `git commit --amend --no-edit` keeping my subject-only message with no trailers, and no push. Never commit on your own initiative.
Propose a commit message only when I ask for one. Format: `type: subject`, no scope, types `feat fix chore ci docs test refactor build perf style revert data`.
Subject line only. No body, no lists, no trailers, no `Co-Authored-By`.

## ADRs

Any decision `docs/DESIGN.md` does not cover that constrains later tasks gets an ADR. Format rules in `docs/adr/README.md`.

Record a deploy in an ADR or `HANDOFF.md` only when something about deploying changes. A routine redeploy needs no record: health reports the commit, and git has the history.

## Dependencies

A new runtime dependency needs an ADR.
