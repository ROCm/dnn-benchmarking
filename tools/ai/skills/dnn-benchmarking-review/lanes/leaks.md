# Lane: leaks (`LEAK`)

This lane judges private details in published text and in the review output. It answers: would anything the user publishes or pastes expose a cluster, site, node, path, user ID, internal tool or link, or credential?

Runs code: no.

Read first: `lanes/common.md`.

The output sweep is also SKILL step 6. The lane report states `Sweep: clean` or lists the hits (`<file>:<line>: <token>`).

## Checks

### DB-22: private details in published text

**Applies when:** always. Sweep the PR's full commit history (`<base>..<head>`), PR title, body,
comments and branch name, and the review output before the user sees or pastes it.

**Look for:** cluster, site and node names, local paths, user IDs, internal tool and harness names,
internal Jira or Confluence links, credentials. The repo is public. CI runs `gitleaks`
(`pr-security-scan.yml`), which finds credentials only.

**Prove it:**

1. Dump the full commit history with
   `git -C <clone> log -p -U0 --format=fuller --diff-merges=remerge <base>..<head>`. That prints
   each commit's author, committer, message and patch, so a leak added in an earlier commit and
   removed in a later commit is still caught (unlike `git diff <base> <head>`). On round `k > 1`,
   check `git -C <clone> merge-base --is-ancestor <prev-head> <head>` using the full 40-character
   `<prev-head>` SHA from `PIN.md`. If it is not an ancestor (a force-push), fetch it
   (`git -C <clone> fetch origin <prev-head>`) and dump `<base>..<prev-head>` too: GitHub keeps
   force-pushed commits reachable, so a leak found only there needs credential rotation and GitHub
   support to purge rather than another commit.
2. Dump the PR title, body, comments and branch name into scratch files.
3. Build a scratch terms file (kept out of review output) by combining `<terms file>` (when given)
   with local environment identifiers: machine hostname (`$COMPUTERNAME`, `hostname`,
   `hostname -f`), username (`$USER` / `$USERNAME`, only when 4 or more characters), and the
   absolute `<clone>` and `<evidence>` paths. Omit `git config user.name`/`user.email` (public on
   commits and noisy in prose) and `$HOME` (already covered by path patterns).
4. Run `python <skill>/leak_sweep.py --terms <scratch terms> <files>` (`leak-patterns.txt` beside
   it; omit `--terms` when empty). Exit 1 lists `<file>:<line>: <token>`. Without `--output` the
   sweep applies no allow-list: use it for the PR's history and text. Add `--output` only for
   review output and PR-body drafts this skill writes; it applies `leak-allow.txt` to the public
   patterns, and their hits are redacted before the user sees them. Credential hits and `--terms`
   hits are never allow-listed. Exit 2 (usage, I/O or undecodable text) is not clean: report the
   file and decode it by hand or inspect it.
5. Sweep the artifacts of every commit, not only those at `<head>`: the history patch shows a
   binary or UTF-16 file only as `Binary files ... differ`, and a file added in one commit and
   removed in a later one is absent from the base and head trees. For each commit in
   `git -C <clone> rev-list --no-merges <base>..<head>`, list its added and modified blobs with
   `git -C <clone> diff-tree -r --no-commit-id --diff-filter=AM <commit>` (new mode, blob ID and
   path per row; skip mode `160000` rows, which are gitlinks such as `aiter` and have no blob, and
   skip a blob ID already seen). Write each blob to a scratch file with
   `git -C <clone> cat-file blob <blob>` and run it through step 4 (`leak_sweep.py` reads
   BOM-marked UTF-16 and UTF-8). Exit 2 on a blob (NUL bytes without a BOM, or other undecodable
   content) is a finding to inspect by hand, never clean. Then run
   `git -C <clone> diff --numstat <base> <head>` (rows with `-` counts) and
   `git -C <clone> diff --summary <base> <head>`. Flag unexpected binaries, archives, caches,
   venvs, screenshots or committed logs, at head or in any earlier commit; each listed file needs a
   stated reason, and images or logs must be opened and inspected.

Classify each hit in the PR's history and text by judgment:

- A hit only on a removed (`-`) line, or already present at `<base>` in the same file: not this
  PR's finding (FUTURE WORK if identifying).
- Commit author and committer identities, and the user segment of the branch name
  (`users/<name>/...`): public once pushed. A finding only when an address exposes a host or
  internal machine name (for example `user@<hostname>.local`), not a normal work or GitHub noreply
  address; the same username inside a path, log or code line still counts as a finding.
- Identifying (a real person, machine, host, path, credential or private system): a finding. Generic
  examples are no finding.
- A TODO or FIXME is a leak only when it names a person, a ticket or an internal system.
- Public: cite the URL. For a GitHub URL outside `ROCm/`, confirm
  `gh api repos/<owner>/<repo> --jq .private` prints `false`; a 404 or any error means not
  confirmed public.
- Otherwise it is a decision for the user, never passed silently.
