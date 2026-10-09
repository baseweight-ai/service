# Agent operating rules

Read this file and `docs/DESIGN.md` before your first edit. Those two files plus the task you were given are your entire specification.

## Repo boundary
You are in `~/projects/baseweight/service`. The sibling `~/projects/baseweight/site` is out of bounds: never edit it, build it, or add a dependency to it. Data crosses between repos as a file a human copies. If a task appears to require touching the sibling, stop and say so.

Host is Windows with WSL; repos are on the WSL side. Run the entire toolchain inside WSL — package manager, tests, build, Docker.

## Session
- One task per session. Do the task you were given and stop.
- Before your first edit, write a plan of ten lines or fewer: files you will touch, tests you will write, order. If it does not fit the task's blast radius, stop and say so.
- Blast radius is binding. Touching an unlisted path requires stopping and asking. This includes reformatting, import reordering, typo fixes, dependency bumps.
- If your diff will exceed ~400 changed lines excluding lockfiles and fixtures, stop and propose a split.
- Before creating a fourth new file in one task, stop and confirm interfaces.

## Invariants
Do not change, inside any task: the evaluation gating policy, the API contract, the dataset derivation strategy, or the locked decisions in `docs/DESIGN.md`. If you believe one is wrong, say so in one paragraph and stop.

## Tests
- Derive expected values from the specification, never from running the code and asserting its output.
- Where a task says hand-computed: compute from the definition and show the arithmetic in a comment.
- Red before green. Write the failing test, run it, paste the failure in `RUNLOG.md`, implement, paste the pass.
- Never weaken a test to make it pass. If a test and an implementation disagree, state which is wrong before changing either.
- No `--no-verify`. No `# noqa` without a one-line justification in the commit body. Never delete a flaky test; quarantine it with a reason.

## Honesty
- Never state a metric, latency, cost or benchmark figure that did not come from a command you ran in this session. Not as an example, not as a placeholder.
- Never claim a test passed, a build succeeded or an endpoint works without executing it. Every such claim needs a `RUNLOG.md` entry with the command, exit code, and last ~20 lines of output. If you did not run it, write "not run".
- Missing credential, dataset or network: stop and report. Do not mock a result and present it as real. Do not add a fallback that fabricates data.
- Resolve every model id, dataset id, image tag and package version against its registry before use. If it does not resolve, stop and report with the closest alternative. Never substitute silently.
- Credentials come from the environment. Commit `.env.example` only. Never print a credential.

## RUNLOG.md
Append-only, one section per task, newest last. Command, exit code, last ~20 lines of output for every claim. An empty section means the task is not done.

## Blocked
State the blocker in one sentence, give two options with trade-offs, wait. If a gate fails and the cause is not obvious within two attempts, `git restore` to the last commit and re-plan.

## Commits
You do not commit. Propose the message. Do not run `git commit`, `git push`, `git rebase`, or `git reset --hard`.
Conventional Commits: `type(scope): subject`, types `feat fix chore ci docs test refactor data`.
Body lists what you verified and the commands used, and what you did not verify. Do not summarise the diff.
Code and generated data go in separate commits.

## ADRs
Anything constraining later tasks gets `docs/adr/NNNN-slug.md`: context, options, decision, consequences. Four short paragraphs.

## Dependencies
A new runtime dependency needs an ADR in the same commit.
