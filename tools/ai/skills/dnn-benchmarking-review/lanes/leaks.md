# Lane: leaks (`LEAK`)

This lane judges private details in published text and in the review output. It answers: would anything the user publishes or pastes expose a cluster, site, node, path, user ID, internal tool or link, or credential?

Runs code: no. Trigger: Always. When the trigger does not hold, the lane returns only `N/A: <reason>`.

Read first: `lanes/common.md`.

The output sweep is also SKILL step 6. The lane report states `Sweep: clean` or lists the hits (`<file>:<line>: <token>`).

## Checks

### DB-22: private details in published text

**Applies when:** always. Sweep the PR's title, body, commit messages and added lines, and the
review output before the user sees or pastes it.

**Look for:** cluster, site and node names, local paths, user IDs, internal tool and harness names,
internal Jira or Confluence links, credentials. The repo is public. CI runs `gitleaks`
(`pr-security-scan.yml`), which finds credentials only.

**Prove it:** `python <skill>/leak_sweep.py --terms <terms file> <files>` (`leak-patterns.txt` beside
it; the private terms file stays outside the repository and is omitted when there is none). Exit 1
lists `<file>:<line>: <token>`. Without `--output` the sweep applies no allow-list: use it for the
PR's diff and text. Add `--output` only for review output and PR-body drafts this skill writes; it
applies `leak-allow.txt`, and their hits are redacted before the user sees them. Classify each hit
in the PR's diff and text by judgment:

- Already present at `<base>` in the same file: not this PR's finding (FUTURE WORK if identifying).
- Identifying (a real person, machine, host, path, credential or private system): a finding. Generic
  examples are no finding.
- A TODO or FIXME is a leak only when it names a person, a ticket or an internal system.
- Public: cite the URL.
- Otherwise it is a decision for the user, never passed silently.
