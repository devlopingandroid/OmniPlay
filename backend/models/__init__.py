"""SQLAlchemy ORM models registered in shared Base metadata."""

from backend.models.agent import Agent
from backend.models.agent_knowledge_base import AgentKnowledgeBase
from backend.models.agent_tool import AgentTool
from backend.models.api_key import APIKey
from backend.models.base import Base, utc_now
from backend.models.document import DOCUMENT_STATUSES, SUPPORTED_DOCUMENT_FILE_TYPES, Document
from backend.models.document_chunk import DocumentChunk
from backend.models.document_embedding import DocumentEmbedding
from backend.models.knowledge_base import KnowledgeBase
from backend.models.message import MESSAGE_ROLES, Message
from backend.models.refresh_token import RefreshToken
from backend.models.session import SESSION_STATUSES, ConversationSession
from backend.models.tool import SUPPORTED_TOOL_TYPES, TOOL_RISK_CLASSIFICATIONS, Tool
from backend.models.tool_credential import SUPPORTED_CREDENTIAL_TYPES, ToolCredential
from backend.models.tool_execution import (
    CONFIRMATION_STATUSES,
    TOOL_EXECUTION_STATUSES,
    ToolExecution,
)
from backend.models.user import User

__all__ = [
    "APIKey",
    "Agent",
    "AgentKnowledgeBase",
    "AgentTool",
    "Base",
    "CONFIRMATION_STATUSES",
    "ConversationSession",
    "DOCUMENT_STATUSES",
    "Document",
    "DocumentChunk",
    "DocumentEmbedding",
    "KnowledgeBase",
    "MESSAGE_ROLES",
    "Message",
    "RefreshToken",
    "SESSION_STATUSES",
    "SUPPORTED_CREDENTIAL_TYPES",
    "SUPPORTED_DOCUMENT_FILE_TYPES",
    "SUPPORTED_TOOL_TYPES",
    "TOOL_EXECUTION_STATUSES",
    "TOOL_RISK_CLASSIFICATIONS",
    "Tool",
    "ToolCredential",
    "ToolExecution",
    "User",
    "utc_now",
]
