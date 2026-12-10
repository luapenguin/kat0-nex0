# Política de Seguridad — `kat0-nex0`

## Alcance y estado

`kat0-nex0` se encuentra en desarrollo activo hacia su MVP (`v0.1.0`). Este documento define los invariantes de seguridad obligatorios de la arquitectura y el canal para reportar vulnerabilidades de forma responsable.

## Invariantes de seguridad (no negociables)

1. **Seguridad de memoria y errores explícitos:**
   - `#![forbid(unsafe_code)]` activo en todo el workspace núcleo.
   - Sin `unwrap()`, `expect()`, `panic!()`, `dbg!()`, `todo!()` ni `unimplemented!()` en rutas de producción.
2. **Integridad de autenticación nativa:**
   - `kat0-nex0` invoca directamente los binarios oficiales instalados (`codex`, `agy`, futuro `opencode`).
   - **Nunca** extrae tokens OAuth, proxia tráfico privado de inferencia ni fusiona binarios oficiales.
3. **Aislamiento del broker MCPHub:**
   - Las credenciales y URL upstream de MCPHub residen exclusivamente en el proceso broker local (`CredentialProvider`, envueltas con `secrecy`).
   - **Nunca** se filtran credenciales a variables de entorno de procesos hijos, prompts, historial, logs ni trazas `--trace-wire`.
   - El broker local escucha únicamente en *loopback* (`127.0.0.1` en puerto efímero) con autenticación por sesión o mediante STDIO aislado.
   - `kat0-nex0` **nunca** modifica automáticamente `~/.codex/config.toml`, `~/.gemini/config/mcp_config.json` ni `context_servers` de Zed.
4. **Autorización de workspace y defensa en profundidad:**
   - El directorio `cwd` recibido por ACP indica contexto, **nunca** otorga confianza ni equivale a un sandbox.
   - El permiso efectivo es siempre la intersección `kat0-nex0 ∩ runtime ∩ SO ∩ MCPHub`; ninguna capa ni adaptador puede debilitar un `Deny` o un `Ask`.
   - Las tablas de políticas (`workspace_policies`, `mcp_tool_grants`) y auditoría (`permission_audit`) se almacenan separadas de las tablas de contexto entregadas a los modelos y son inmutables frente a *prompt injection*.
   - El directorio de datos locales (`~/.local/share/nex0/`) y la base SQLite (`nex0.db`) se protegen con permisos restrictivos de propietario en Unix (`0700` / `0600`).
5. **Validación en bordes y aislamiento de subprocesos:**
   - `#[serde(deny_unknown_fields)]` en `~/.config/nex0/nex0.toml` y cuotas acotadas para mensajes, salidas de herramientas y presupuestos de handoff.
   - Subprocesos lanzados con `tokio::process::Command` y argumentos separados (sin shell), aislados en grupos de procesos Unix (`process_group(0)`) con terminación ordenada `SIGTERM → gracia → SIGKILL` vía `rustix::process`.

## Límites explícitos

- `kat0-nex0` no sustituye los sandboxes del sistema operativo ni las restricciones nativas de los runtimes externos.
- No se reintentan automáticamente turnos en estado `uncertain` cuyos efectos externos no estén confirmados.
- Las salidas de herramientas MCP y el historial de agentes previos se delimitan explícitamente como datos no confiables frente a *prompt injection*.

## Reporte responsable de vulnerabilidades

Si encuentras una vulnerabilidad de seguridad:

1. **No** abras un *issue* público con detalles explotables ni incluyas tokens, credenciales o rutas privadas.
2. Usa **GitHub Security Advisories** (reporte privado del repositorio) describiendo:
   - Componente/crate afectado y versión o commit.
   - Pasos reproducibles mínimos e impacto esperado.
   - Mitigación sugerida si la conoces.
3. Mantendremos confidencialidad durante el análisis, la corrección y las pruebas de regresión antes de publicar el aviso.
