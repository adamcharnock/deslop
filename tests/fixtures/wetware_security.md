# THE SECURITY MODEL

## Sandbox the call. Not the process.

Your agent might touch dozens of tools—your code, third-party MCP servers, code generated at runtime, and tools passed in by other agents.

Each one runs in its own WASM cell. The boundary is the call itself. **If you didn't pass something in, it's not there.**

You don't need to audit everything just to run it.
