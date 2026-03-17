"""Entry point for `python -m claude_history`."""
from claude_history.server import mcp

mcp.run(transport="stdio")
