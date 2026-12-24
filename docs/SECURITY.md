# Security and publication notes

- Secrets are read from environment variables and are not committed.
- `.env` files are ignored; `.env.example` contains placeholders only.
- Ollama uses a local HTTP endpoint and does not require credentials in this project.
- The optional Gemini key is supplied only through `GEMINI_API_KEY` at runtime.
- Local SQLite research history under `data/` is ignored by Git.
- No broker credentials, execution credentials, model binaries, or private financial data belong in this repository.

Before publishing changes, run a repository-wide secret scan and review `git
status --ignored` for unexpected files.
