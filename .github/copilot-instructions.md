# Copilot instructions for TextToSql

## Solution overview
- `Graphrag.Hnsw.slnx` contains 12 projects targeting **.NET 11** (C# 15, nullable enabled, implicit usings)

## Command line options (both projects)


## Architecture and conventions


## Logging (important for MCP)
- Use **Serilog** through `Microsoft.Extensions.Logging` abstractions (`ILogger<T>` injected by DI). Do not use `Serilog.Log` static calls in application code.

## Configuration
- `appsettings.json` is copied to the output directory (`CopyToOutputDirectory`).

## Code style
- Follow the existing style: file-scoped or block namespaces as already used in each file, 4 spaces indentation, `var` when the type is obvious, `PascalCase` for public members, `_camelCase` for private fields.
- Make minimal, focused changes. Do not reformat unrelated code.
- Add comments only to explain non-obvious decisions (for example why stdout must stay clean).
- Write all generated code documentation (XML doc comments, README/docs files) and all code comments in **English**, even when the conversation with the user is in another language.

## Build and test
- Build: `dotnet build Graphrag.Hnsw.slnx`.
- Log files are generated under `bin\...\logs`; do not commit them (`logs/` must be git-ignored).
- Always build before finishing a change, and verify on disk that edits were actually saved.
