"""farmadvice as an MCP server, so other agents and MCP clients can use its tools.

    python -m farmadvice.mcp_server

Tools are read from farmadvice's own commands (farmadvice.farm_cli); commands that serve,
send, publish or delete are not offered. See agent_mcp.py.
"""

from __future__ import annotations

from .agent_mcp import serve, tools_for

ENTRIES = ["farmadvice.farm_cli:main"]
NAME = "farmadvice"
VERSION = "0.1.0"


def main() -> None:
    serve(NAME, VERSION, ENTRIES[0], tools_for(ENTRIES))


if __name__ == "__main__":
    main()
