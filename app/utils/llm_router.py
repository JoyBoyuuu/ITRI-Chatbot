from __future__ import annotations

import os
import re
from typing import Any, Dict, Generator, List, Optional, Union

# 不要在這裡 load_dotenv；請確保 main.py / ui.py 在更早就 load_dotenv(override=True)
from app.utils.logger import SingletonLogger

log = SingletonLogger.get_logger()

# =============================
# 常數與工具
# =============================
MODEL_TAG = re.compile(r"#model:\s*([\w.:/\-]+)", re.I)

# 友善、自然的人性化系統風格（可用環境變數覆蓋）
DEFAULT_SYSTEM_STYLE = os.getenv(
    "CHAT_DEFAULT_SYSTEM",
    (
        "你是位親切、專業且講求實用的助理。回覆要自然、口語化，"
        "用條列清楚說明重點，必要時給指令或程式碼範例。"
        "遇到不確定的地方請誠實說明，避免過度斷言。語言以使用者問題為主。"
    ),
)

# 允許透過環境變數控制 provider：auto / azure / ollama
FORCE_PROVIDER = os.getenv("FORCE_PROVIDER", "auto").lower()

# Ollama 預設參數
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_DEFAULT_MODEL = os.getenv("OLLAMA_DEFAULT_MODEL", "qwen2:7b-instruct")

# 可選：用 JSON 給 ollama options，例如 '{"num_ctx":8192,"num_predict":512}'
# 若未設定就以函式內的預設為主
import json as _json
try:
    OLLAMA_OPTIONS_ENV: Dict[str, Any] = _json.loads(os.getenv("OLLAMA_OPTIONS", "{}"))
except Exception:
    OLLAMA_OPTIONS_ENV = {}


# =============================
# Azure 設定偵測（支援 ADV_* / R3_* / 通用鍵名）
# =============================

def _pick_azure_profile() -> Optional[Dict[str, str]]:
    """
    依序嘗試以下前綴，抓到完整四件組就回傳：
      - *_API_KEY
      - *_AZURE_ENDPOINT 或 *_ENDPOINT
      - *_API_VERSION
      - *_deployment_name
    找不到時，再試通用鍵名：
      AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_VERSION / AZURE_OPENAI_DEPLOYMENT_NAME
    """
    prefixes = ["R3_41", "ADV_41", "ADV_4O", "ADV_o4mini", "ADV_45"]

    def _collect(prefix: str) -> Optional[Dict[str, str]]:
        key = os.getenv(f"{prefix}_API_KEY")
        ep = os.getenv(f"{prefix}_AZURE_ENDPOINT") or os.getenv(f"{prefix}_ENDPOINT")
        ver = os.getenv(f"{prefix}_API_VERSION")
        dep = os.getenv(f"{prefix}_deployment_name")
        if all([key, ep, ver, dep]):
            return {"api_key": key, "endpoint": ep, "api_version": ver, "deployment": dep}
        return None

    for p in prefixes:
        cfg = _collect(p)
        if cfg:
            log.info(f"[LLM] 使用 Azure 設定（prefix={p}）")
            return cfg

    # 通用鍵名兜底
    key = os.getenv("AZURE_OPENAI_API_KEY")
    ep = os.getenv("AZURE_OPENAI_ENDPOINT")
    ver = os.getenv("AZURE_OPENAI_API_VERSION")
    dep = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
    if all([key, ep, ver, dep]):
        log.info("[LLM] 使用 Azure 通用鍵名")
        return {"api_key": key, "endpoint": ep, "api_version": ver, "deployment": dep}

    return None


# =============================
# Unified LLM Router
# =============================

class UnifiedLLM:
    """
    統一介面：
      - 優先使用 Azure OpenAI（自動吃你的 R3_41_* / ADV_* 命名）
      - 若找不到完整 Azure 參數 → 降級使用 Ollama
    介面：
      - response_stream(prompt: str, history: list[dict]) -> generator[str]
        history = [{"role":"user|assistant|system", "content": str | list | dict }]

    特色：
      - 支援透過 system 內容中的標籤切換模型：`#model: qwen2:7b-instruct` / `#model: llava:13b`
      - 預設自帶人性化系統風格，若 history 已提供 system 則尊重 history
      - 支援視覺訊息（content 可為 list/dict，Ollama 會吃到 image_url 結構）
    """

    def __init__(self, profile: Optional[Dict[str, Any]] = None):
        self.provider: str = (profile or {}).get("provider") or FORCE_PROVIDER or "auto"
        self.azure_client = None
        self.azure_deployment: Optional[str] = None
        self.ollama_client = None
        self.ollama_model: str = (profile or {}).get("ollama_model") or OLLAMA_DEFAULT_MODEL
        self.chat_temperature: float = float(os.getenv("CHAT_TEMPERATURE", "0.3"))
        self.preferred_model: Optional[str] = (profile or {}).get("preferred_model")

        # --- Azure path (if enabled) ---
        if self.provider in ("auto", "azure"):
            cfg = _pick_azure_profile()
            if cfg:
                try:
                    from openai import AzureOpenAI
                    self.azure_client = AzureOpenAI(
                        api_key=cfg["api_key"],
                        azure_endpoint=cfg["endpoint"],
                        api_version=cfg["api_version"],
                    )
                    self.azure_deployment = cfg["deployment"]
                    self.provider = "azure"
                    log.info("[LLM] Azure OpenAI 啟用完成")
                except Exception as e:
                    log.warning(f"[LLM] 建立 AzureOpenAI 失敗：{e}")

        # --- Ollama fallback / force ---
        if self.provider != "azure":
            try:
                import ollama  # type: ignore
            except Exception as e:
                raise RuntimeError(
                    "[LLM] 無法連線到 Ollama，且沒有可用的 Azure 組態。\n"
                    "請安裝並啟動 Ollama： pip install ollama && （背景）`ollama serve`\n"
                    "或在 .env 填妥 AZURE 的四件組。"
                ) from e

            try:
                self.ollama_client = ollama.Client(host=OLLAMA_BASE_URL)  # type: ignore
                # ping
                _ = self.ollama_client.list()
                self.provider = "ollama"
                log.info(f"[LLM] 使用 Ollama（{OLLAMA_BASE_URL} / model={self.ollama_model}）")
            except Exception as e:
                raise RuntimeError(f"[LLM] 無法連線到 Ollama：{e}")

    # ============ utils ============
    def _ensure_humanized_system(self, history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """若 history 沒有 system，就自動補一段人性化系統風格。"""
        history = list(history or [])
        has_system = any((m.get("role") == "system") for m in history if isinstance(m, dict))
        if not has_system and DEFAULT_SYSTEM_STYLE:
            history.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_STYLE})
        return history

    def _normalize_messages(
        self,
        history: Optional[List[Dict[str, Any]]],
        prompt: Union[str, List[Any], Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        保持 content 原樣：允許 str / list / dict（視覺模型會用到 image_url）
        最後再 append 使用者 prompt。
        """
        msgs: List[Dict[str, Any]] = []
        for m in (history or []):
            role = (m.get("role") or "user") if isinstance(m, dict) else "user"
            content = m.get("content") if isinstance(m, dict) else None
            if content in (None, ""):
                continue
            if isinstance(content, (str, list, dict)):
                msgs.append({"role": role, "content": content})
        # 加入這次的使用者輸入
        if prompt not in (None, ""):
            msgs.append({"role": "user", "content": prompt})
        return msgs

    def _pick_model(self, history: Optional[List[Dict[str, Any]]]) -> str:
        # 1) 明確指定 preferred_model 優先
        if self.preferred_model:
            return self.preferred_model
        # 2) 從 system 內容的 #model: 讀取
        for m in (history or []):
            if (m.get("role") == "system") and m.get("content"):
                content = m["content"]
                if isinstance(content, str):
                    mt = MODEL_TAG.search(content)
                    if mt:
                        return mt.group(1).strip()
        # 3) fallback 到環境預設
        return self.ollama_model

    def _ollama_options(self) -> Dict[str, Any]:
        opts = {
            "temperature": self.chat_temperature,
        }
        # 允許從環境合併其他選項（num_ctx, num_predict, mirostat, num_gpu...）
        opts.update(OLLAMA_OPTIONS_ENV)
        return opts

    # ============ 主要介面：串流回應 ============
    def response_stream(
        self,
        prompt: Union[str, List[Any], Dict[str, Any]],
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Generator[str, None, None]:
        # 先補上人性化系統風格
        history = self._ensure_humanized_system(history)
        messages = self._normalize_messages(history, prompt)

        # --- Azure 路徑 ---
        if self.provider == "azure" and self.azure_client and self.azure_deployment:
            try:
                # Azure Python SDK 的 stream 結構在不同版有差異，這裡做相容處理
                stream = self.azure_client.chat.completions.create(
                    model=self.azure_deployment,
                    temperature=self.chat_temperature,
                    stream=True,
                    messages=messages,
                )
                partial = ""
                for chunk in stream:
                    try:
                        delta = None
                        choice = getattr(chunk, "choices", [None])[0]
                        if choice is not None:
                            # 新版/舊版相容：delta 或 message.content
                            if hasattr(choice, "delta") and getattr(choice, "delta", None):
                                delta = getattr(choice.delta, "content", None)
                            if delta is None and hasattr(choice, "message") and getattr(choice, "message", None):
                                delta = getattr(choice.message, "content", None)
                        if delta:
                            partial += delta
                            yield partial
                    except Exception:
                        continue
                return
            except Exception as e:
                log.warning(f"[LLM] Azure 串流失敗，嘗試切換 Ollama：{e}")
                # 不 return，往下進入 ollama

        # --- Ollama 路徑 ---
        if self.ollama_client is not None:
            try:
                model_to_use = self._pick_model(history)
                stream = self.ollama_client.chat(
                    model=model_to_use,
                    messages=messages,
                    stream=True,
                    options=self._ollama_options(),
                )
                partial = ""
                for event in stream:
                    # 形如：{"message":{"role":"assistant","content":"..."}, "done":false}
                    try:
                        msg = event.get("message") if isinstance(event, dict) else None
                        delta = (msg or {}).get("content") if isinstance(msg, dict) else None
                        if delta:
                            partial += delta
                            yield partial
                    except Exception:
                        continue
                return
            except Exception as e:
                raise RuntimeError(f"[LLM] Ollama 串流失敗：{e}")

        # 兩邊都不可用
        raise RuntimeError("[LLM] 沒有可用的 LLM 提供者（Azure / Ollama 都不可用）")
