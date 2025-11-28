from __future__ import annotations

import os
import json
import time
import gradio as gr
from typing import Any, Dict, TypedDict, List
import inspect
from dotenv import load_dotenv

from app.utils.llm_router import UnifiedLLM

class WelcomeMsg(TypedDict):
    tab1_result_markdown: str

from app.utils.gpt_model import GPT41_model
from app.utils.qdrant import Qdrant_AI_Search
from app.utils.agent_setup import build_agent_with_tools
from .interface_builder import build_full_interface

# 讀取 .env（優先使用 .env 的設定）
load_dotenv(override=True)

print("[UI] build_full_interface loaded from:", inspect.getsourcefile(build_full_interface))

darkMode_js = """
function refresh() {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'dark') {
        url.searchParams.set('__theme', 'dark');
        window.location.href = url.href;
    }
}
"""

def _join_under(root: str, maybe_path: str) -> str:
    """
    將設定中的路徑參數正規化：
    - 若為絕對路徑或以 'http' 開頭，原樣返回
    - 否則視為相對於 ROOT_DIR 的路徑
    """
    if not maybe_path:
        return root
    p = str(maybe_path)
    if os.path.isabs(p) or p.lower().startswith("http"):
        return p
    return os.path.join(root, p)


class ITRI_UI:
    """
    - ✅ 預設使用 Azure GPT（依 .env 自動偵測）
    - 也提供本機 Ollama（可切換）
    - 與介面搭配：workflow 圖片根目錄、圖片根目錄、collection 與 pdf_list 皆由 dataset 控制
    """
    def __init__(self, ROOT_DIR: str):
        self.ROOT_DIR: str = ROOT_DIR

        # ── 讀 UI 設定 ─────────────────────────────────
        ui_config_path = os.path.join(ROOT_DIR, "config/uiconfig.json")
        with open(ui_config_path, "r", encoding="utf-8") as f:
            self.ui_config: Dict[str, Any] = json.load(f)

        self.datasets: Dict[str, Dict[str, Any]] = self.ui_config.get("datasets", {})
        if not self.datasets:
            # 後備預設
            self.datasets = {
                "DEFAULT": {
                    "collection": os.getenv("collection_name", "LDI_0807"),
                    "image_folder": self.ui_config.get("LDI_image_folder", "img/LDI_PDF"),
                    "workflow_folder": self.ui_config.get("LDI_workflow_folder", "img/LDI_workflow"),
                    "pdf_list": self.ui_config.get("pdf_list", []),
                }
            }

        # ── 資料集與暫存路徑 ─────────────────────────────
        self.active_ds: str = os.getenv("dataset_name") or next(iter(self.datasets.keys()))
        self.apply_dataset(self.active_ds)

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        temp_dir = os.path.join(self.ROOT_DIR, self.ui_config.get("output_folder", "output/gradio"))
        self.save_dir: str = os.path.join(temp_dir, f"temp_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)

        # 版本與深色模式
        self.version_str: str | None = os.getenv("ee_version", "dev")
        self.darkMode_js = darkMode_js

        # Welcome 文字
        self.welcome_msg: WelcomeMsg = {
            "tab1_result_markdown": "# PVD 資料搜尋:\n請輸入要搜尋的內容\n\n"
        }
        self.history_file = os.path.join(self.save_dir, "qa_history.jsonl")

        # ====== 模型 Profile（預設 Azure，自動從環境抓） ======
        base_host = os.getenv("OLLAMA_HOST", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
        self.llm_profiles: Dict[str, Dict[str, Any]] = {
            # Azure（讓 UnifiedLLM 自動偵測 ADV_*/R3_*/通用鍵名）
            "Azure: Default (GPT 4.1)": {"provider": "azure"},

            # 你已安裝在 Ollama 的模型（文字）
            "Ollama: Qwen2 7B Instruct": {"provider": "ollama", "ollama_model": "qwen2:7b-instruct", "ollama_host": base_host},
            "Ollama: Qwen2 (latest)":    {"provider": "ollama", "ollama_model": "qwen2:latest",       "ollama_host": base_host},
            "Ollama: Llama3 (latest)":   {"provider": "ollama", "ollama_model": "llama3:latest",      "ollama_host": base_host},
            "Ollama: Llama4 (latest)":   {"provider": "ollama", "ollama_model": "llama4:latest",      "ollama_host": base_host},
            "Ollama: GPT-OSS (latest)":  {"provider": "ollama", "ollama_model": "gpt-oss:latest",     "ollama_host": base_host},
            "Ollama: Phi4-Reasoning":    {"provider": "ollama", "ollama_model": "phi4-reasoning:latest","ollama_host": base_host},
            # 視覺
            "Ollama: LLaVA (latest)":    {"provider": "ollama", "ollama_model": "llava:latest",        "ollama_host": base_host},
            "Ollama: LLaVA 13B":         {"provider": "ollama", "ollama_model": "llava:13b",           "ollama_host": base_host},
            "Ollama: moondream":         {"provider": "ollama", "ollama_model": "moondream:latest",    "ollama_host": base_host},
        }
        # ✅ 預設用 Azure
        self.active_llm_profile = "Azure: Default (GPT 4.1)"
        self.gpt = self._build_llm_from_profile(self.active_llm_profile)

    @staticmethod
    def _caption_fn(image_path: str) -> str:
        return os.path.splitext(os.path.basename(image_path or ""))[0]

    @staticmethod
    def _ocr_fn(image_path: str) -> str:
        return ""

    def apply_dataset(self, name: str) -> None:
        """
        套用某個 dataset 的設定：
        - collection 名稱
        - PDF 圖片根目錄（給 Tab1 & 其他檢索圖）
        - workflow 圖片根目錄（給 Workflow viewer）
        - pdf_list（供下拉）
        - 建立 Qdrant 搜索器與工具鏈
        """
        if name not in self.datasets:
            raise KeyError(f"Dataset '{name}' not found in uiconfig.json")
        ds = self.datasets[name]

        # pdf_list
        self.pdf_list: List[str] = list(ds.get("pdf_list", []))
        if "不指定" not in self.pdf_list:
            self.pdf_list.append("不指定")

        # 根目錄（支援絕對路徑 or 相對 ROOT_DIR）
        self.LDI_image_folder: str = _join_under(self.ROOT_DIR, ds.get("image_folder", "img/LDI_PDF"))
        self.LDI_workflow_folder: str = _join_under(self.ROOT_DIR, ds.get("workflow_folder", "img/LDI_workflow"))

        # Qdrant 搜尋器
        collection_name = ds.get("collection") or os.getenv("collection_name", "LDI_0807")
        self.Q_AI_search: Qdrant_AI_Search = Qdrant_AI_Search(collection_name, recreate=False)
        self.gpt41: GPT41_model = GPT41_model(qdrant=self.Q_AI_search)

        # 工具鏈（將 root 傳給 tools，便於檢索結果對應圖檔）
        self.agent, self.agent_tools = build_agent_with_tools(
            qa=self.Q_AI_search,
            image_root=self.LDI_image_folder,
            workflow_root=self.LDI_workflow_folder,
            caption_fn=None,
            ocr_fn=None,
            llm=None,
        )
        self.active_ds = name
        print(f"[UI] dataset={name} | collection={collection_name} | image_root={self.LDI_image_folder} | workflow_root={self.LDI_workflow_folder}")

        allowed = {
            self.ROOT_DIR,
            self.LDI_image_folder,
            self.LDI_workflow_folder,
        }
        # 你目前實際用到的兩個實體資料夾（datasheet 與 workflow 圖片）
        for extra in [
            "/home/r300LDI/464206_Ryan/PVD/pho_path",
            "/home/r300LDI/464206_Ryan/PVD/Workflow/pho_path",
        ]:
            if os.path.exists(extra):
                allowed.add(extra)

        # 如果未來想從 .env 或 uiconfig.json 加更多資料夾，也可以在這裡 append 進來
        env_extra = os.getenv("LDI_EXTRA_ALLOWED_PATHS", "")
        for p in [x.strip() for x in env_extra.split(":") if x.strip()]:
            if os.path.exists(p):
                allowed.add(p)

        self.allowed_paths = sorted(allowed)

    def build_interface(self) -> gr.Blocks:
        return build_full_interface(self)

    def _build_llm_from_profile(self, name: str) -> UnifiedLLM:
        prof = self.llm_profiles.get(name)
        if not prof:
            name = next(iter(self.llm_profiles))
            prof = self.llm_profiles[name]
            self.active_llm_profile = name
        # 若指定了 Ollama 主機，把它寫進環境，UnifiedLLM 會讀 OLLAMA_BASE_URL
        host = prof.get("ollama_host")
        if host:
            os.environ["OLLAMA_BASE_URL"] = host
        # 正規化成 UnifiedLLM 期望的鍵名
        uprof = {
            "provider": prof.get("provider", "azure"),
            "ollama_model": prof.get("ollama_model"),
            "preferred_model": prof.get("ollama_model"),
        }
        return UnifiedLLM(uprof)

    def apply_llm_profile(self, name: str):
        self.gpt = self._build_llm_from_profile(name)
        self.active_llm_profile = name
