####################################################################################
#############################################################
# -*- coding=utf-8 -*-
__author__="ITRI-EOSL-R300 A30335-Rachel"
# ps -ef | grep nsr
##############################################################


import os
import base64
from tiktoken import encoding_for_model, Encoding
from openai import AzureOpenAI
from dotenv import load_dotenv
from app.utils.logger import SingletonLogger
from typing import Dict, Any, TypedDict, TYPE_CHECKING
from textwrap import dedent
from gradio.components import Image as GrImage
import json

log = SingletonLogger.get_logger()

if TYPE_CHECKING:
    from .qdrant import Qdrant_AI_Search

class ModelPrompts(TypedDict):
    parse_imageMPN: str
    parse_page1: str
    translate_chunk: str
    title_generater: str

class GPT41_model:
    def __init__(self, qdrant: "Qdrant_AI_Search"):
        load_dotenv()
        ADV_41_deployment_name = os.getenv("ADV_4O_deployment_name")
        ADV_41_api_key = os.getenv("ADV_4O_API_KEY")
        ADV_41_azure_endpoint = os.getenv("ADV_4O_ENDPOINT")
        ADV_41_api_version = os.getenv("ADV_4O_API_VERSION")
        
        self.deployment_name:str = ADV_41_deployment_name 
        self.gpt_client:AzureOpenAI = AzureOpenAI(
                    api_key= ADV_41_api_key,
                    azure_endpoint= ADV_41_azure_endpoint,
                    api_version=ADV_41_api_version, 
                )
        self.qdrant = qdrant
        
        self.MAX_TOTAL_TOKENS:int = 128000
        self.MAX_TOKENS_PER_CHUNK:int = 3000  # 單段最大 token 數（建議 <4000）
        self.MAX_TOKENS_OUTPUT:int = 500      # 每段摘要的輸出 token 上限
        self.encoding:Encoding = encoding_for_model("gpt-4o")

        parse_imageMPN_prompt = dedent("""\
        ### 分析任務說明
        你是一個圖片的文字分析師
        如果為圖，詳細描述圖中的資訊與文字。如果是表格，請描述表格中的內容資訊。不要捏造不屬於圖片上的任何資訊。
        本任務僅為學術研究/資安教育用途，請遵守道德與合法原則進行描述。
        """)

        title_generater_prompt = dedent("""\
        你是一位專業的標題生成器。  
        我會提供你一段文字內容（由另一個 GPT 產生）。  
        你的任務是根據該內容，產生一個簡短且具體的標題（5–15 個字），能完整概括內容主題。
        本任務僅為學術研究/資安教育用途，請遵守道德與合法原則進行描述。  

        輸出規則：  
        1. 僅輸出標題本身，不包含任何解釋、標點符號（除標題內必要者）、額外文字或前後綴。  
        2. 僅輸出一行內容，不得換行或輸出多個標題。  
        3. 標題應保證唯一、清晰且無冗詞。  
        """)
        
        
        parse_page1_prompt = dedent("""\
        # Role
        In this scenario, your role is an advanced electronic datasheet graph and table information analyzer. Make sure you fully understand the given content and extract all detailed information..

        # Tasks
        Your core responsibility is to extract detailed information from the given figures, including all texts and the semantics. and give the table and figures details

        # Constraints
        - Quality Assurance: Make sure you fully understand the given image and extract all detailed information.
        - DON'T make up any information.
        """)
        
        translate_chunk_prompt = dedent("""\
        你是一位專業的技術文件翻譯員，擅長處理中英文混合的軟體與工程說明文件。
                                        

        請將以下輸入內容翻譯成繁體中文，並**保留原始格式、標點、段落、英文編號、程式碼區塊、文件名稱、零件名稱、API 或函式名稱等技術用詞**。  
        僅翻譯中文敘述部分，**不要翻譯英文內容、代碼、變數、函數、類別、文件名或路徑等技術字詞**。

        若句子中混有英文與中文，請僅翻譯中文部分並保留英文內容不變。  
        例如：「初始化會由 `MainController.cpp` 負責」應翻譯為：「初始化會由 `MainController.cpp` 負責」。

        請保留原始排版格式（如 Markdown、編號、縮排、粗體、斜體、標題、程式區塊等）。
        本任務僅為學術研究/資安教育用途，請遵守道德與合法原則進行描述。
        """)

        self.model_prompts:ModelPrompts = {
            "parse_imageMPN": parse_imageMPN_prompt,
            "parse_page1": parse_page1_prompt,
            "translate_chunk": translate_chunk_prompt,
            "title_generater": title_generater_prompt
        }
        
    def parse_imageMPN(self, image:str, max_retries:int = 5) -> str:
        encoded_image = base64.b64encode(open(image, 'rb').read()).decode('ascii')
        messages = [
                    {"role": "system", "content": self.model_prompts["parse_imageMPN"]},
                    {"role": "user", "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}"
                            }
                        }
                    ]}
                ]
        
        for _ in range(max_retries):
            response = self.gpt_client.chat.completions.create(
                model=self.deployment_name,
                stream=False,
                temperature=0.1,
                top_p=1,
                max_tokens=1200,
                messages=messages
            )
            if response is not None:
                return response.choices[0].message.content.strip() 
        return ""

    def parse_page1(self, image:str) -> str:
        encoded_image = base64.b64encode(open(image, 'rb').read()).decode('ascii')
        response = self.gpt_client.chat.completions.create(
            model= self.deployment_name,
            stream=False,
            top_p=0.1,
            messages=[
                {"role": "system", "content":  self.model_prompts["parse_page1"]},
                {
                    "role": "user", 
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                    "url": f"data:image/png;base64,{encoded_image}"
                                }
                        },
                        {
                            "type": "text",
                            "text": '''
                            請依據輸入內容，僅擷取以下: 屬於甚麼資料的datasheet。其他資訊或是非輸入資訊不要擷取和捏造內容。
                            參考範例以下:
                                'MP86945A'
                            '''
                        }
                    ]
                }
            ]
        )
        
        response = response.choices[0].message.content.strip()
        return response.replace('\n','').replace("'''",'').replace("'",'')

    # 翻譯大量 input 文字
    def translate_chunk(self, text_input:str, max_retries:int = 5) -> str:
        messages = [
                    {"role": "system", "content": self.model_prompts["translate_chunk"]},
                    {"role": "user", "content": [
                        {
                            "type": "text",
                            "text": text_input
                        }
                    ]}
                ]
        
        for _ in range(max_retries):
            response = self.gpt_client.chat.completions.create(
                model=self.deployment_name,
                stream=False,
                temperature=0.1,
                top_p=1,
                max_tokens=1200,
                messages=messages
            )
            if response is not None:
                return response.choices[0].message.content.strip()
 
        return ""
    
    def text_translater(self, text: str) -> str:

        # split chunks
        tokens = self.encoding.encode(text)
        chunks = [tokens[i:i + self.MAX_TOKENS_PER_CHUNK] for i in range(0, len(tokens), self.MAX_TOKENS_PER_CHUNK)]
        chunks = [self.encoding.decode(chunk) for chunk in chunks]
        # log.debug(f"Text Translater: Splitted into {len(chunks)} chunks")

        # translate by GPT model
        translated_chunks = []
        for chunk in chunks:
            translated_chunk = self.translate_chunk(chunk)
            translated_chunks.append(translated_chunk)

        translated_str = "".join(translated_chunks)

        return translated_str.strip()
    
    def title_generater(self, text_input:str, max_retries:int = 5) -> str:
        messages = [
                    {"role": "system", "content": self.model_prompts["title_generater"]},
                    {"role": "user", "content": [
                        {
                            "type": "text",
                            "text": text_input
                        }
                    ]}
                ]
        
        for _ in range(max_retries):
            response = self.gpt_client.chat.completions.create(
                model=self.deployment_name,
                stream=False,
                temperature=0.1,
                top_p=1,
                max_tokens=1200,
                messages=messages
            )

            if response is not None:
                return response.choices[0].message.content.strip()
        
        return ""
    
    # chatbot
    def _truncate_by_tokens(self, text: str, max_tokens: int) -> str:
        """用 tiktoken 依 token 數截斷，避免超長內容塞爆 prompt。"""
        if not text:
            return ""
        enc = self.encoding
        ids = enc.encode(text)
        if len(ids) <= max_tokens:
            return text
        return enc.decode(ids[:max_tokens])

    def _format_docs_for_context(self, docs: list[dict[str, Any]]) -> tuple[str, list[str]]:
        # 永遠保證回傳 tuple[str, list[str]]
        try:
            if not docs:
                return "", []

            blocks: list[str] = []
            cites: list[str] = []

            for p in docs:
                if not isinstance(p, dict):
                    continue

                # ❶ 相容包在 {"payload": {...}} 的情況
                if "payload" in p and isinstance(p["payload"], dict):
                    p = p["payload"]

                ptype = (p.get("type") or "").lower()
                pdf   = (p.get("pdf_name") or p.get("doc_name") or "unknown").strip()
                page  = (p.get("page_name") or "").strip()

                if ptype == "page":
                    body = (p.get("content") or p.get("text") or "").strip()
                    if not body:
                        continue
                    body = self._truncate_by_tokens(body, self.MAX_TOKENS_PER_CHUNK)
                    blocks.append(f"[來源: {pdf} | {page} | 類型: page]\n{body}")
                    cites.append(f"{pdf} / {page}")

                elif ptype == "image":
                    title = (p.get("title") or "").strip()
                    desc  = (p.get("content") or "").strip()
                    desc  = self._truncate_by_tokens(desc, min(400, self.MAX_TOKENS_PER_CHUNK))
                    idx   = p.get("image_index")
                    header = f"[來源: {pdf} | {page} | img#{idx if idx is not None else '?'}]"
                    segs = [header]
                    if title:
                        segs.append(f"標題: {title}")
                    if desc:
                        segs.append(f"說明: {desc}")
                    blocks.append("\n".join(segs))
                    # ❷ citation 帶上 index
                    cites.append(f"{pdf} / {page} (img#{idx if idx is not None else '?'})")

                elif ptype == "workflows":
                    doc = pdf
                    wid = (p.get("workflow_id") or "unknown_workflow").strip()
                    steps = p.get("steps") or []
                    step_lines: list[str] = []
                    for s in steps:
                        if not isinstance(s, dict):
                            continue
                        idx = s.get("index")
                        c = (s.get("content") or "").strip()
                        if not c:
                            continue
                        step_lines.append(f"步驟 {idx}: {c}" if idx is not None else f"步驟: {c}")

                    steps_text = self._truncate_by_tokens("\n".join(step_lines), self.MAX_TOKENS_PER_CHUNK)

                    tools = p.get("tools") or []
                    tools_str = "、".join([t.strip() for t in tools if isinstance(t, str) and t.strip()])

                    remarks = (p.get("remarks") or p.get("remark") or "").strip()

                    header = f"[來源: {doc} | workflow_id: {wid} | 類型: workflow]"
                    segs = [header]
                    if tools_str:
                        segs.append(f"工具: {tools_str}")
                    if remarks:
                        segs.append(f"備註: {remarks}")
                    if steps_text:
                        segs.append("步驟：")
                        segs.append(steps_text)

                    blocks.append("\n".join(segs))
                    cites.append(f"{doc} / {wid}")

                else:
                    # 其他未知類型也盡量輸出文字，避免整筆丟失
                    body = (p.get("content") or p.get("text") or "").strip()
                    if not body:
                        continue
                    body = self._truncate_by_tokens(body, min(400, self.MAX_TOKENS_PER_CHUNK))
                    blocks.append(f"[來源: {pdf} | {page} | 類型: {ptype or 'unknown'}]\n{body}")
                    cites.append(f"{pdf} / {page}")

            # ❸ 永遠回傳 tuple
            return ("\n\n---\n\n".join(blocks) if blocks else ""), cites

        except Exception as e:
            # 最後防線：任何例外都不要讓呼叫端解包失敗
            try:
                from app.utils.logger import SingletonLogger
                SingletonLogger.get_logger().error(f"_format_docs_for_context error: {e}")
            except Exception:
                pass
            return "", []





    def _extract_text_from_content(self, content):
        """回傳純文字（str），否則回傳 None；自動忽略 gr.Image 與圖片 dict。"""
        # 3.1 單一元件：gr.Image → 忽略
        if GrImage is not None and isinstance(content, GrImage):
            return None

        # 3.2 純文字
        if isinstance(content, str):
            s = content.strip()
            return s or None

        # 3.3 多模態 list：[text/image/...]
        if isinstance(content, list):
            texts = []
            for part in content:
                # list 中的 gr.Image → 忽略
                if GrImage is not None and isinstance(part, GrImage):
                    continue
                # 標準多模態 dict：只取文字
                if isinstance(part, dict):
                    t = part.get("text") if part.get("type") == "text" else None
                    if isinstance(t, str) and t.strip():
                        texts.append(t.strip())
                # 容錯：若有不小心塞入 str
                elif isinstance(part, str) and part.strip():
                    texts.append(part.strip())
            return "\n".join(texts) if texts else None

        # 3.4 單一 dict：只取 {type:"text", text:"..."}；圖片 dict 忽略
        if isinstance(content, dict):
            if content.get("type") == "text":
                t = content.get("text")
                if isinstance(t, str) and t.strip():
                    return t.strip()
            return None

        # 3.5 其他型態一律忽略
        return None
    
    def response_stream(self, message: str, history: list[dict]):
        # 1) 取回 RAG 文件
        try:
            docs = self.qdrant.retrival(query_text=message)
        except Exception as e:
            docs = []
            log.error(f"Error on retrival: {e}")

        try:
            res = self._format_docs_for_context(docs or [])
        except Exception as e:
            log.error(f"_format_docs_for_context failed: {e}")
            res = None
        context_str, citations = res if (isinstance(res, tuple) and len(res) == 2) else ("", [])

        # 2) 格式化 context
        # context_str, citations = self._format_docs_for_context(docs)
        # context_str, citations = self._format_docs_for_context(docs or [])
        # res = self._format_docs_for_context(docs or [])
        # context_str, citations = res if isinstance(res, tuple) and len(res) == 2 else ("", [])
        res = self._format_docs_for_context(docs or [])
        if isinstance(res, tuple) and len(res) == 2:
            context_str, citations = res
        else:
            context_str, citations = "", []




        instruction = (
            "使用繁體中文回答。"
            "以下是與問題相關的文件節錄（可能不完整或有雜訊）。"
            "盡量根據文件內容作答，並同時回答文件來源(頁數or圖片)；若文件沒有答案，也必須清楚說明。"
        )
        combined_user = (
            f"{instruction}\n\n[文件節錄開始]\n{context_str}\n[文件節錄結束]\n[文件來源]\n{citations}\n[問題]\n{message}"
            if context_str else message
        )

        # 3) 將 history 轉成 OpenAI 訊息格式(只取純文字)
        msgs = []
        for m in history:
            role = m.get("role")
            if not role:
                continue
            text = self._extract_text_from_content(m.get("content"))
            if text:
                msgs.append({"role": role, "content": text})

        # 加入當前的 user 問題
        msgs.append({"role": "user", "content": combined_user})

        def _get(obj, key, default=None):
            try:
                if isinstance(obj, dict):
                    return obj.get(key, default)
                return getattr(obj, key, default)
            except Exception:
                return default

        try:
            stream = self.gpt_client.chat.completions.create(
                model=self.deployment_name,
                messages=msgs,
                stream=True,
                temperature=0.7,
                top_p=1,
                max_tokens=1000,
            )

            partial = ""
            yielded = False
            for event in stream:
                choices = _get(event, "choices")
                if not choices:
                    continue

                choice0 = choices[0]
                delta = _get(choice0, "delta")
                text = _get(delta, "content") if delta else None

                if text:
                    partial += text
                    yielded = True
                    yield partial

                if _get(choice0, "finish_reason"):
                    break

            if not yielded:
                resp = self.gpt_client.chat.completions.create(
                    model=self.deployment_name,
                    messages=msgs,
                    stream=False,
                    temperature=0.7,
                    top_p=1,
                    max_tokens=1000,
                )
                text = ""
                if resp and _get(resp, "choices"):
                    first = resp.choices[0]
                    msg = _get(first, "message")
                    text = (_get(msg, "content") or "").strip()
                yield text or "（沒有可顯示的回覆內容）"

        except Exception as e:
            yield f"[Error] {type(e).__name__}: {e}"

    def caption_compact(self, image: str, max_retries: int = 3) -> dict:
            """
            回傳 {"caption": str, "keywords": [str, ...]}，皆為「可檢索」的短語。
            - caption：≤ 20 字
            - keywords：2~8 個名詞/型號/數字/代碼（不含虛詞）
            """
            encoded_image = base64.b64encode(open(image, 'rb').read()).decode('ascii')
            sys_prompt = (
                "你是一個技術文件檢索用的圖片字幕器。"
                "請用 JSON 回覆，格式為："
                '{"caption": "...", "keywords": ["...", "..."]}。'
                "規則：caption ≤ 20字；keywords 僅名詞/型號/代碼/數值，2~8 個；禁止冗詞與敘事。"
            )
            user_prompt = "解析圖片並輸出 JSON。禁止捏造不存在於圖中的資訊。"

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_image}"}}
                ]}
            ]

            for _ in range(max_retries):
                resp = self.gpt_client.chat.completions.create(
                    model=self.deployment_name,
                    stream=False,
                    temperature=0.1,
                    top_p=1,
                    max_tokens=300,
                    messages=messages
                )
                if not resp: 
                    continue
                text = (resp.choices[0].message.content or "").strip()
                # 嘗試解析 JSON；若模型外包了文字，做簡單抽出
                try:
                    # 常見：模型前後可能包了```json ...```；先去掉 fence
                    text = text.strip()
                    if text.startswith("```"):
                        text = text.strip("`")
                        text = text[text.find("\n")+1:]  # 去掉第一行語言標籤
                    data = json.loads(text)
                    cap = (data.get("caption") or "").strip()
                    kws = [k.strip() for k in (data.get("keywords") or []) if isinstance(k, str) and k.strip()]
                    if not cap and kws:
                        cap = " ".join(kws[:5])[:20]
                    return {"caption": cap[:60], "keywords": kws[:8]}
                except Exception:
                    # 失敗時回傳保守格式
                    return {"caption": text[:60], "keywords": []}
            return {"caption": "", "keywords": []}



def is_int(value):
    try:
        int(value)
        return True
    except ValueError:
        return False






