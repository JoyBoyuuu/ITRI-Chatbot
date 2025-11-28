# app/utils/agent_setup.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import os

from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import AzureChatOpenAI

from app.utils.qdrant import Qdrant_AI_Search
from app.utils.qdrant_tools import make_qdrant_mm_tools 

print("[AGENT] agent_setup loaded from:", __file__, flush=True)


@dataclass
class AgentContext:
    qa: Qdrant_AI_Search
    image_root: str
    workflow_root: str
    llm: AzureChatOpenAI
    caption_fn: Callable[[str], str]
    ocr_fn: Callable[[str], str]


def build_agent_with_tools(
    *,
    qa: Qdrant_AI_Search,
    image_root: str,
    workflow_root: str,
    caption_fn: Callable[[str], str],
    ocr_fn: Callable[[str], str],
    llm: Optional[AzureChatOpenAI] = None,
):
    """
    建立 agent 與四個多模態工具，回傳 (agent, tool_api_dict)。
    """
    llm = llm or AzureChatOpenAI(
        azure_endpoint=os.getenv("ADV_4O_ENDPOINT"),
        azure_deployment=os.getenv("ADV_4O_deployment_name"),
        openai_api_version=os.getenv("ADV_4O_API_VERSION"),
        api_key=os.getenv("ADV_4O_API_KEY"),
        temperature=0.2,
    )

    ctx = AgentContext(
        qa=qa, image_root=image_root, workflow_root=workflow_root,
        llm=llm, caption_fn=caption_fn, ocr_fn=ocr_fn
    )

    tools, tool_api = make_qdrant_mm_tools(ctx)

    agent = create_react_agent(
        llm, tools=tools, checkpointer=MemorySaver(),
        state_modifier="你具備多模態檢索與UI輸出能力。"
    )

    print("[AGENT] build_agent_with_tools ready. Returning agent & tool_api.", flush=True)
    return agent, tool_api
