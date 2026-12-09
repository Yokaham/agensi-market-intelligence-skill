# Agensi Compatibility Investigation

**Target Platform:** Agensi (`https://www.agensi.io`)  
**Investigation Date:** 2026-12-09

## 1. Verified Platform Specifications
Based on Agensi public documentation and ecosystem specifications:

- **Skill Format:** Agensi uses the open **`SKILL.md`** standard (progressive disclosure: YAML frontmatter metadata -> Markdown instructions -> optional `scripts/`, `references/`, `assets/`).
- **Tool Invocation & Protocol:** Agensi integrates with agent clients (Claude Code, Cursor, Codex CLI, Gemini CLI) via the **Model Context Protocol (MCP)**. Discovery and execution use `search_skills`, `get_skill`, `quote_tool`, and `run_tool`.
- **Tool Permissions & Limits:** Creator APIs (`submit_skill`, `update_skill`, `set_skill_tools`) cap platform tools at **10 tools per skill** and support `allowed-tools` least-privilege frontmatter scoping.
- **Tool-Call Pricing & Approval:** Agensi separates price discovery (`quote_tool`) from execution (`run_tool`), enabling user/agent cost approval prior to billable invocations.
- **Security Scanning & Publishing Review:** Submissions undergo an **8-point automated security scan** (file structure validation, dangerous command patterns, secrets detection, environment variable harvesting checks, network access auditing, obfuscation detection, prompt injection screening) plus **human editorial review**.

## 2. Design Implications for This Skill
1. **No hardcoded secrets or env-var harvesting:** All API keys (if any optional provider is used) must be injected via explicit runtime configuration, never scanned from `os.environ` indiscriminately.
2. **Minimal dependencies:** Core package depends only on `pydantic` and `pyyaml` so it passes network/dependency audits cleanly.
3. **Strict `SKILL.md` compliance:** `SKILL.md` sits at the repository root with concise YAML frontmatter (`name`, `description`, `allowed-tools`) and clear procedural workflow instructions.
4. **Clean separation from `hybrid-ai-trading-agent`:** No broker execution, no order routing, and no dependency on `hybrid_agent`.
