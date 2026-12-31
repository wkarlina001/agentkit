"""Model Context Protocol: a small synchronous client (stdio and Streamable HTTP) and the
bridge that turns a server's tools into registry tools."""

from .bridge import McpConnection, connect_for_patterns, connect_server, mcp_tool_name, select_tools, servers_for_patterns
from .client import HttpTransport, McpClient, McpError, McpTool, StdioTransport
from .config import McpConfig, McpServerSpec, load_mcp_config, parse_mcp_config, read_mcp_yaml, resolve_secrets

__all__ = [
    "HttpTransport",
    "McpClient",
    "McpConfig",
    "McpConnection",
    "McpError",
    "McpServerSpec",
    "McpTool",
    "StdioTransport",
    "connect_for_patterns",
    "connect_server",
    "load_mcp_config",
    "mcp_tool_name",
    "parse_mcp_config",
    "read_mcp_yaml",
    "resolve_secrets",
    "select_tools",
    "servers_for_patterns",
]
