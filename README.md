# kat0-nex0

> **Multiple agents. One session. Shared tools. Fewer tokens.**

Orquestador multiagente multiproveedor en **Rust** centrado en sesión para **Zed Editor** y cualquier cliente compatible con **ACP (Agent Client Protocol)**.

> **Estado:** En fase de diseño y preparación de prueba de concepto (PoC). Todavía no existe un binario ni una implementación publicada.

## ¿Qué problema resuelve?

`kat0-nex0` permite que distintos agentes de IA —comenzando por **Codex** (`codex app-server`) y **Antigravity** (`agy acp`), con soporte futuro para **OpenCode** y otros runtimes ACP— continúen el trabajo dentro de una **misma sesión lógica**, conservando historial, decisiones, estado de tareas, resultados de herramientas y cambios del proyecto sin tener que repetir contexto al cambiar de agente.

`kat0-nex0` utiliza directamente los binarios oficiales instalados: **no** reemplaza Zed ni los runtimes externos, **no** fusiona binarios y **no** intercepta tráfico privado de inferencia ni extrae tokens OAuth de suscripciones personales.

## Los cuatro pilares

| Pilar | Responsabilidad |
|---|---|
| **Shared Session Engine** | Una sesión lógica compartida (SQLite WAL + FTS5, historial *append-only*, checkpoints y handoffs incrementales) mapeada a las sesiones nativas de cada agente. |
| **Centralized MCP Manager** | Configurar **MCPHub** una sola vez en `kat0-nex0` y exponer un broker MCP local autenticado a los agentes compatibles sin modificar sus configuraciones globales ni exponer credenciales upstream. |
| **Context Optimization Engine** | Reducir los tokens transferidos en cada handoff mediante checkpoints incrementales, recuperación selectiva, deduplicación (`blake3`), descubrimiento progresivo de herramientas MCP y compresión local con **LLMLingua-2** (protegiendo código, diffs, comandos, instrucciones y errores críticos). |
| **Workspace Permission Manager** | Autorizar el directorio del proyecto una sola vez (por sesión o de forma persistente y revocable) y traducir una política común a los sandboxes y aprobaciones de cada runtime, aplicando siempre la intersección de permisos (`kat0-nex0 ∩ runtime ∩ SO ∩ MCPHub`). |

## Runtimes y protocolos objetivo

- **Frontend:** Servidor **ACP** para Zed u otros clientes compatibles (`kat0-nex0 acp`).
- **Runtimes nativos iniciales:**
  - OpenAI Codex CLI (`codex app-server`)
  - Google Antigravity CLI (`agy acp --process-per-session`)
  - OpenCode (`opencode acp`, planificado para etapas posteriores)
- **Herramientas:** Cliente/broker **MCP** hacia MCPHub (Streamable HTTP autenticado).

## Roadmap previsto

1. **PoC de validación de riesgos:** selector ACP unificado en Zed, handoff bidireccional (`Codex → Antigravity → Codex`), broker MCPHub con perfiles limpios, permisos de workspace en sandboxes reales y benchmark local de LLMLingua-2.
2. **`v0.1.0` — MVP integrado:** los cuatro pilares integrados en binario nativo en Rust con pruebas automatizadas y de seguridad.
3. **`v0.2.0+` — Optimización y colaboración:** refinamiento del backend de compresión nativo, delegación/revisión multiagente, soporte adicional de runtimes y concurrencia acotada.

## Licencia

Distribuido bajo la licencia **Apache-2.0**. Consulta [LICENSE](LICENSE) para más detalles.
