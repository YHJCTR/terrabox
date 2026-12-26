"""Routes for toolkits and tool execution."""

from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Form, File, UploadFile
from sqlalchemy.orm import Session

from ..db.session import get_db
from ..db import models as m
from .factory import RouterConfig, SDK_CONFIG, GUI_CONFIG
from .deps import current_user_from_api_key, current_user_from_jwt
from ..core.schemas import (
    ToolSpecOut, ToolkitOut, ExecuteRequestIn, ExecuteResponseOut,
)
from ..core.services import ToolService
from ..core.utils.uploads import save_upload_files
from ..core.utils.runtime_paths import prepare_runtime_context

import json


# Business logic helpers (shared between SDK/GUI)

def _get_tools_with_status(db: Session, user_id: str) -> list[ToolSpecOut]:
    return ToolService.get_tools_with_status(db, user_id)


def _get_tool_with_status_or_404(db: Session, user_id: str, slug: str) -> ToolSpecOut:
    tool = ToolService.get_tool_with_status(db, user_id, slug)
    if not tool:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tool not found"
        )
    return tool


def _get_toolkits_with_status(db: Session, user_id: str) -> list[ToolkitOut]:
    return ToolService.get_toolkits_with_status(db, user_id)


async def _execute_tool(db: Session, user_id: str, slug: str, request: ExecuteRequestIn) -> ExecuteResponseOut:
    return await ToolService.execute_tool(db, user_id, slug, request)


def _resolve_slug(slug: str, db: Session, user_id: str) -> str:
    """Resolve a potentially underscored slug (from LLM) back to a dotted slug."""
    if "." in slug:
        return slug
    
    # Get all tools to find a match
    tools = _get_tools_with_status(db, user_id)
    for tool in tools:
        if tool.slug.replace(".", "_") == slug:
            return tool.slug
            
    return slug


# =============================================================================
# Router Factory Implementation
# =============================================================================

def make_tools_router(config: RouterConfig) -> APIRouter:
    """Create a tools router with the specified configuration.
    
    Args:
        config: Router configuration (prefix, auth dependency, etc.)
        
    Returns:
        Configured APIRouter with all tools endpoints
    """
    router = APIRouter(
        prefix=config.prefix,
        tags=[f"tools-{config.prefix.split('/')[-1]}"]
    )
    
    @router.get("/tools", response_model=list[ToolSpecOut])
    def get_tools(
        toolkit: str | None = None,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get all tools with their availability status."""
        return _get_tools_with_status(db, current_user.user_id)

    @router.get("/tools/definitions/openai", response_model=List[Dict[str, Any]])
    def get_tools_openai_format(
        toolkit: str | None = None,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get tools in OpenAI function calling format."""
        tools = _get_tools_with_status(db, current_user.user_id)
        if toolkit:
            tools = [t for t in tools if t.toolkit_slug == toolkit]
            
        openai_tools = []
        for tool in tools:
            if tool.status != "available": continue
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": tool.slug.replace(".", "_"),
                    "description": tool.description,
                    "parameters": tool.parameters or {"type": "object", "properties": {}}
                }
            })
        return openai_tools

    @router.get("/tools/definitions/anthropic", response_model=List[Dict[str, Any]])
    def get_tools_anthropic_format(
        toolkit: str | None = None,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get tools in Anthropic tool use format."""
        tools = _get_tools_with_status(db, current_user.user_id)
        if toolkit:
            tools = [t for t in tools if t.toolkit_slug == toolkit]
            
        anthropic_tools = []
        for tool in tools:
            if tool.status != "available": continue
            anthropic_tools.append({
                "name": tool.slug.replace(".", "_"),
                "description": tool.description,
                "input_schema": tool.parameters or {"type": "object", "properties": {}}
            })
        return anthropic_tools

    @router.get("/tools/definitions/gemini", response_model=List[Dict[str, Any]])
    def get_tools_gemini_format(
        toolkit: str | None = None,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get tools in Google Gemini format."""
        tools = _get_tools_with_status(db, current_user.user_id)
        if toolkit:
            tools = [t for t in tools if t.toolkit_slug == toolkit]
            
        funcs = []
        for tool in tools:
            if tool.status != "available": continue
            funcs.append({
                "name": tool.slug.replace(".", "_"),
                "description": tool.description,
                "parameters": tool.parameters or {"type": "object", "properties": {}}
            })
        return [{"function_declarations": funcs}]

    @router.get("/tools/{slug}", response_model=ToolSpecOut)
    def get_tool_detail(
        slug: str,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get a specific tool with its availability status."""
        return _get_tool_with_status_or_404(db, current_user.user_id, slug)

    @router.get("/toolkits", response_model=list[ToolkitOut])
    def get_toolkits(
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Get all toolkits with their tools' availability status."""
        return _get_toolkits_with_status(db, current_user.user_id)

    @router.post("/tools/{slug}/execute", response_model=ExecuteResponseOut)
    async def execute_tool(
        slug: str,
        request: ExecuteRequestIn,
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db)
    ):
        """Execute a tool."""
        real_slug = _resolve_slug(slug, db, current_user.user_id)
        return await _execute_tool(db, current_user.user_id, real_slug, request)

    @router.post("/tools/{slug}/execute-multipart", response_model=ExecuteResponseOut)
    async def execute_tool_multipart(
        slug: str,
        inputs: str = Form(...),
        metadata: Optional[str] = Form(None),
        files: List[UploadFile] = File(...),
        current_user: m.User = Depends(config.current_user_dep),
        db: Session = Depends(get_db),
    ):
        """Execute a tool with file uploads (multipart/form-data)."""
        try:
            inputs_dict: Dict[str, Any] = json.loads(inputs or "{}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid inputs JSON: {e}")

        metadata_dict: Dict[str, Any] = {}
        if metadata:
            try:
                metadata_dict = json.loads(metadata)
            except Exception:
                metadata_dict = {}

        real_slug = _resolve_slug(slug, db, current_user.user_id)
        runtime_metadata = prepare_runtime_context(
            current_user.user_id,
            real_slug,
            execution_id=metadata_dict.get("execution_id"),
        )
        metadata_dict.update(runtime_metadata)

        saved_paths = await save_upload_files(files, upload_dir=runtime_metadata["upload_dir"])

        # Modality-neutral contract for remote-sensing inputs. Keep image aliases
        # below for existing tools and clients that still expect them.
        if saved_paths:
            # The GUI sends the parameter name for each uploaded file in the
            # same order as ``files``. Bind those paths to the actual tool
            # argument (for example ``input_path`` or ``gpkg``); otherwise
            # tools with non-image file parameters only see the generic alias.
            file_param_names = metadata_dict.get("file_param_names") or []
            if isinstance(file_param_names, list):
                grouped: dict[str, list[str]] = {}
                for param_name, saved_path in zip(file_param_names, saved_paths):
                    if isinstance(param_name, str) and param_name:
                        grouped.setdefault(param_name, []).append(saved_path)
                for param_name, paths in grouped.items():
                    inputs_dict[param_name] = paths if len(paths) > 1 else paths[0]

            inputs_dict["files"] = saved_paths
            inputs_dict["data_files"] = saved_paths
            inputs_dict["uploaded_files"] = saved_paths

        # Write back to image/images; also populate legacy image_path/image_paths keys
        if len(saved_paths) > 1:
            inputs_dict["images"] = saved_paths
            inputs_dict["image_paths"] = saved_paths  # backward compatibility
        elif saved_paths:
            inputs_dict["image"] = saved_paths[0]
            inputs_dict["images"] = saved_paths
            inputs_dict["image_path"] = saved_paths[0]  # backward compatibility
            inputs_dict.setdefault("image_paths", saved_paths)

        request_in = ExecuteRequestIn(inputs=inputs_dict, metadata=metadata_dict or None)
        return await _execute_tool(db, current_user.user_id, real_slug, request_in)

    return router

# =============================================================================
# Create SDK and GUI routers using factory
# =============================================================================

# Create SDK router (API Key authentication)
sdk_router = make_tools_router(SDK_CONFIG)

# Create GUI router (JWT authentication)  
gui_router = make_tools_router(GUI_CONFIG)


# Export routers for main app
__all__ = ["sdk_router", "gui_router", "make_tools_router"]
