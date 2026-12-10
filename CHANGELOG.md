# Changelog

Todos los cambios relevantes de `kat0-nex0` se documentan en este archivo siguiendo [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [Versionado Semántico](https://semver.org/lang/es/).

## [Unreleased]

### Added
- Verificación declarativa y portable consolidada exclusivamente en `kat0-pipeline.toml` (`kat0-pipeline check --strict-portable` y `kat0-pipeline exec`, sin `.github/workflows/`).
- Política de seguridad en `SECURITY.md` y registros de decisiones de arquitectura iniciales en `docs/adr/` (`ADR-0001` y `ADR-0002`).
- Esquema SQLite v2 en `kat0-nex0-store` (`runtime_sessions`, `task_state`, `workspace_snapshots`, `payload_blobs`, `mcp_tool_grants`, `token_metrics`, `model_cache`), permisos restrictivos en Unix (`0700`/`0600`) y fachada asíncrona `AsyncSqliteStore` con hilo dedicado y canal acotado.
- Soporte en `kat0-nex0-core` para credenciales GUI en `McpServerConfig` (`keyring_service`, `keyring_account`, `token_command`), límites configurables de tamaño de mensajes y salidas (`PayloadLimits`), y trazador redactado `WireTracer` respaldado por `SecretRedactor`.
- Supervisor de grupos de procesos en `kat0-nex0-runtimes` con apagado ordenado `SIGTERM → periodo de gracia → SIGKILL` vía `rustix::process` sin `unsafe`.
- Bandera global `--trace-wire` en la CLI `kat0-nex0`, uso de `AsyncSqliteStore` en comandos de CLI y diagnósticos ampliados en `kat0-nex0 doctor`.
- Bootstrap inicial del workspace Rust modular (`kat0-nex0-core`, `kat0-nex0-context`, `kat0-nex0-store`, `kat0-nex0-mcp`, `kat0-nex0-runtimes`, `kat0-nex0`), `deny.toml` (`Apache-2.0` + bloqueo de `openssl`) y `kat0-pipeline.toml`.
