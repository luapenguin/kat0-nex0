# kat0-nex0

> **Multiple agents. One session. Shared tools. Fewer tokens.**

A session-centric, multi-provider agent orchestrator written in **Rust** for **Zed Editor** and any **ACP (Agent Client Protocol)**-compatible client.

> **Status:** In the design and proof-of-concept (PoC) preparation phase. No binary or implementation has been published yet.

## What problem does it solve?

`kat0-nex0` lets different AI agents continue working within the **same logical session** without having to repeat context when switching agents. It preserves conversation history, decisions, task state, tool results, and project changes. Initial targets are **Codex** (`codex app-server`) and **Antigravity** (`agy acp`), with **OpenCode** and other ACP runtimes planned for later.

`kat0-nex0` uses the installed official binaries directly. It does **not** replace Zed or external runtimes, merge binaries, intercept private inference traffic, or extract OAuth tokens from personal subscriptions.

## The four pillars

| Pillar | Responsibility |
|---|---|
| **Shared Session Engine** | Maintain a shared logical session (SQLite WAL + FTS5, *append-only* history, checkpoints, and incremental handoffs) mapped to each agent's native sessions. |
| **Centralized MCP Manager** | Configure **MCPHub** once in `kat0-nex0` and expose an authenticated local MCP broker to compatible agents without modifying their global settings or exposing upstream credentials. |
| **Context Optimization Engine** | Reduce the number of tokens transferred in each handoff through incremental checkpoints, selective retrieval, deduplication (`blake3`), progressive MCP tool discovery, and local compression with **LLMLingua-2**, while preserving code, diffs, commands, instructions, and critical errors. |
| **Workspace Permission Manager** | Authorize the project directory once (per session or through a persistent, revocable grant) and translate a common policy into each runtime's sandbox and approval mechanisms, always enforcing the intersection of permissions (`kat0-nex0 ∩ runtime ∩ OS ∩ MCPHub`). |

## Target runtimes and protocols

- **Frontend:** An **ACP** server for Zed or other compatible clients (`kat0-nex0 acp`).
- **Native runtimes:**
  - OpenAI Codex CLI (`codex app-server`)
  - Google Antigravity CLI (`agy acp --process-per-session`)
  - OpenCode (`opencode acp`, planned for a later stage)
- **Tools:** An **MCP** client and broker that connects to MCPHub over authenticated Streamable HTTP.

## Roadmap

1. **Risk validation PoC:** A unified ACP selector in Zed, bidirectional handoffs (`Codex → Antigravity → Codex`), an MCPHub broker tested with clean profiles, workspace permissions tested in real sandboxes, and a local LLMLingua-2 benchmark.
2. **`v0.1.0` — Integrated MVP:** All four pillars integrated into a native Rust binary, with automated tests and security tests.
3. **`v0.2.0+` — Optimization and collaboration:** Improvements to the native compression backend, multi-agent delegation and review, support for more runtimes, and bounded concurrency.

## License

Distributed under the **Apache-2.0** license. See [LICENSE](LICENSE) for details.
