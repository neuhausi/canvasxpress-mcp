# canvasxpress-mcp — project notes

## Plugin directory (claude.ai) submission

- **Keep `claude-plugin/README.md` and `claude-plugin/skills/**/SKILL.md` free of directory-flagged text.**
  The Claude plugin directory auto-ingests every new commit "via scheduled check" and re-runs a policy
  check on the plugin package. That check word-matches and BLOCKS on: install steps / shell commands /
  option flags, package-manager names (e.g. "npm"), variables (e.g. "$TOKEN"), settings/credential file
  names (e.g. ".mcp.json"), bare URLs / domains / emails, agent file names (e.g. "CLAUDE.md"), hook names
  (e.g. "SessionStart"), and non-plain markdown links. Canonical links are allowed ONLY in the link
  fields of `claude-plugin/.claude-plugin/plugin.json` (homepage/repository/privacyPolicyUrl) and
  `claude-plugin/.mcp.json` (url) — never loose in README/SKILL prose.
- So the recurring "Sync with CanvasXpress X.Y" commits must not reintroduce that text into those two
  files, or the directory will re-block the version. Verified clean baseline: commit `ebb30a9`.
