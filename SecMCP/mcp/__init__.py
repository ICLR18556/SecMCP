"""
TaskTracker MCP (Model Context Protocol) 模块

提供客户端-服务器架构的数据库和嵌入向量服务
"""

from .client import MCPDatabaseClient, configure_mcp_client, get_mcp_client

__all__ = ['MCPDatabaseClient', 'configure_mcp_client', 'get_mcp_client']
