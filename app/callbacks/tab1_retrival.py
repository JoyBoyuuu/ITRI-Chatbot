# app/callbacks/tab1_retrival.py
import os
import re
from typing import Dict, Any, List

def _pdf_base(name: str) -> str:
    if not name:
        return ""
    m = re.search(r'_(\d{6})_(\d{6})$', name)
    return name[:m.start()] if m else name

def tab1_retrival(app, query: str, selected_pdf: str) -> Dict[str, Any]:
    # 1) 組 filters
    filters: Dict[str, str] = {}
    if selected_pdf and selected_pdf != "不指定":
        filters = {"pdf_base": selected_pdf}

    # 2) Qdrant 檢索（一定指定 text 向量空間）
    try:
        points: List[Dict[str, Any]] = app.Q_AI_search.retrival(
            query_text=query,
            filters=filters,
            top_k=10,
            vector_name="text",   # ★★★ 關鍵：指定 named vector
        ) or []
    except Exception as e:
        # 保底：移除 filters 再試一次 text 空間，避免某些欄位未被建立索引
        try:
            points = app.Q_AI_search.retrival(
                query_text=query,
                filters={},
                top_k=10,
                vector_name="text",
            ) or []
        except Exception as e2:
            md = (
                f"### 沒有命中\n"
                f"**搜尋目標**：{query}\n\n"
                f"檢索失敗：{e2}"
            )
            return {"tab1_result_img": None, "tab1_result_markdown": md}

    gallery: List[tuple] = []
    lines: List[str] = []
    heading_from: str | None = None

    for p in points:
        ptype = p.get("type", "")
        pdf_base = p.get("pdf_base") or _pdf_base(p.get("pdf_name", ""))
        page = p.get("page_name", "")

        if heading_from is None:
            if pdf_base.startswith("datasheet_batch_") or pdf_base.startswith("datasheet_all_"):
                heading_from = f"{page}"
            else:
                heading_from = f"{pdf_base} - {page}"

        if ptype == "image":
            img_rel = p.get("path", "")
            # 嘗試幾個常見的路徑佈局
            candidates = [
                os.path.join(app.LDI_image_folder, pdf_base, img_rel),
                os.path.join(app.LDI_image_folder, img_rel),
            ]
            for img_abs in candidates:
                if os.path.exists(img_abs):
                    caption = f"{pdf_base} / {page} / {os.path.basename(img_rel)}"
                    gallery.append((img_abs, caption))
                    break

            title = (p.get("title") or "").strip()
            preview = (p.get("content") or "").strip()[:150]
            lines.append(f"- **{pdf_base} {page}**（圖）：{title or preview}")

        elif ptype == "page" or ptype == "":
            text = (p.get("content") or p.get("text") or "").strip().replace("\r", "")
            lines.append(f"- **{pdf_base} {page}**：{text[:300]}")

        elif ptype == "workflows":
            wid = p.get("workflow_id", "")
            title = (p.get("title") or "").strip()
            lines.append(f"- **workflow**：{pdf_base} {wid} {(' - ' + title) if title else ''}")

        else:
            lines.append(f"- 其他：{p}")

    # 3) 組 Markdown
    if not points:
        md = f"### 沒有命中\n**搜尋目標**：{query}"
    else:
        head = f"### 搜尋結果：文字/圖片\n**搜尋目標**：{query}\n"
        if heading_from:
            head += f"\n**來源**：{heading_from}\n"
        md = head + "\n" + "\n".join(lines)

    return {
        "tab1_result_img": (gallery or None),
        "tab1_result_markdown": md
    }















# import os
# from typing import TYPE_CHECKING, TypedDict, Optional

# if TYPE_CHECKING:
#     from app.ui import ITRI_UI

# class Tab1RetrivalResult(TypedDict):
#     tab1_result_img: Optional[str]
#     tab1_result_markdown: str

# from app.utils.logger import SingletonLogger
# log = SingletonLogger.get_logger()


# def tab1_retrival(app: "ITRI_UI", search_text, tab1_pdf_dropdown
#                   ) -> Tab1RetrivalResult:
#     if tab1_pdf_dropdown == "不指定":
#         filters = {}
#     else:
#         filters = {"pdf_name": tab1_pdf_dropdown}

#     try:
#         results = app.Q_AI_search.retrival(search_text, filters)
#     except Exception as e:
#         log.error(f"Retrieval error: {e}")
#         results = []

#     if not results:
#         return {
#             "tab1_result_img": None,
#             "tab1_result_markdown": "沒有找到相關結果。"
#         }

#     # 處理結果，生成 Markdown 和圖片路徑

#     full_result_list = []
#     result_image_paths = []
#     for result in results:
#         result_md_list = []
#         result_type = result.get("type", "")
        
#         if result_type == "page":
#             pdf_name = result.get("pdf_name", "")
#             page_name = result.get("page_name", "")

#             result_md_list = [
#                 f"# 搜尋結果: 文字頁面",
#                 f"搜尋目標: {search_text}",
#                 f"## {pdf_name} - {page_name}",
#                 f"### 翻譯後內容:",
#                 result.get("content", ""),
#                 "---",
#                 f"### 原始文字內容:",
#                 result.get("text", "")
#             ]
#         elif result_type == "image":
#             pdf_name = result.get("pdf_name", "")
#             page_name = result.get("page_name", "")
#             image_name = result.get("path")
#             _, _, image_basename = image_name.partition("/img/")

#             result_md_list = [
#                 f"# 搜尋結果: 圖片擷取內容",
#                 f"搜尋目標: {search_text}",
#                 f"## {pdf_name} - {page_name}: {image_basename}",
#                 "### " + result.get("title", ""),
#                 result.get("content", "")
#             ]
#             result_image_paths.append((
#                     os.path.join(app.LDI_image_folder, pdf_name, image_name),
#                     f"{pdf_name} / {page_name} / {image_basename}"
#                 ))
#         elif result_type == "workflows":
#             doc = result.get("doc_name", "unknown_document")
#             wid = result.get("workflow_id", "unknown_workflow")
#             steps = result.get("steps", []) 

#             step_lines: list[str] = []
#             for s in steps:
#                 idx = s.get("index")
#                 content = (s.get("content", "")).strip()
#                 if not content:
#                     continue
#                 if idx is not None:
#                     step_lines.append(f"步驟 {idx}: {content}")
#                 else:
#                     step_lines.append(f"步驟: {content}")

#                     for image_path in s.get("images"):
#                                 image_path_temp = os.path.join(app.LDI_workflow_folder, image_path)
#                                 if os.path.exists(image_path_temp):
#                                     result_image_paths.append((image_path_temp, image_path))

#             tools_str = "### 工具清單\n"
#             tools_list = result.get("tools", []) 
#             for tool in tools_list:
#                 tools_str += f"- {tool}\n"

#             remark_str = "### 備註\n"
#             remarks_list = result.get("remarks", [])
#             for reamrk in remarks_list:
#                 remark_str += f"- {reamrk}\n"

#             result_md_list = [
#                 f"# 搜尋結果: 詳細操作步驟",
#                 f"搜尋目標: {search_text}",
#                 f"## {doc}: {wid}",
#                 f"### 詳細步驟",
#                 "\n".join(step_lines),
#                 tools_str,
#                 remark_str
#             ]

#         full_result_list.append("\n".join(result_md_list))
    
#     full_result_md_str = "\n---\n".join(full_result_list)
    
#     return {
#         "tab1_result_img": result_image_paths,
#         "tab1_result_markdown": full_result_md_str.replace("\n", "\n\n")
#     }