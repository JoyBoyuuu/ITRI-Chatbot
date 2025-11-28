# -*- coding: utf-8 -*-
import os
import re
import gradio as gr
from typing import TYPE_CHECKING
import json
import time
import typing

from app.utils.logger import SingletonLogger
log = SingletonLogger.get_logger()

__UI_SCHEMA_VERSION__ = "UI-SCHEMA v4.6 (Tab2 支援圖片輸入 + 左側圖片分頁 + 右側檢索結果分頁 + workflow步驟進聊天)"

if TYPE_CHECKING:
    from .ui import ITRI_UI


def build_full_interface(app: "ITRI_UI") -> gr.Blocks:
    with gr.Blocks(title="LDI Chatbot", js=app.darkMode_js) as demo:
        gr.Markdown(f"**{__UI_SCHEMA_VERSION__}**")

        # ========== 頂列 ==========
        with gr.Row():
            gr.Button(
                value=f"Version: {app.version_str}",
                icon=os.path.join(app.ROOT_DIR, "img/ITRI_logo.png"),
                interactive=False,
                scale=1,
            )
            reset_button = gr.Button(value="Reset All", scale=1)

            dataset_dd = gr.Dropdown(
                label="資料集",
                value=app.active_ds,
                choices=list(app.datasets.keys()),
                interactive=True,
                scale=2,
            )
            model_dd = gr.Dropdown(
                label="回答模型",
                value=getattr(app, "active_llm_profile", None)
                or (list(getattr(app, "llm_profiles", {"(未設定)": {}}).keys())[0]),
                choices=list(getattr(app, "llm_profiles", {"(未設定)": {}}).keys()),
                interactive=True,
                scale=2,
            )
            with gr.Column(scale=3):
                gr.Markdown("")

        # ========== 共用工具 ==========
        def _as_payload(p: dict) -> dict:
            return p.get("payload", p) if isinstance(p, dict) else {}

        def _flatten_points(points):
            return [_as_payload(p) for p in (points or []) if isinstance(p, dict)]

        def _resolve_image_fullpath(payload) -> str | None:
            if not isinstance(payload, dict):
                return None
            rel = (payload or {}).get("path") or ""
            if not rel:
                return None
            folder = payload.get("pdf_folder") or payload.get("pdf_name") or ""
            if not folder:
                return None
            candidates = [folder]
            m = re.search(r"_[0-9]{6}_[0-9]{6}$", folder)
            if m:
                candidates.append(folder[:m.start()])
            for cand in candidates:
                full = os.path.join(app.LDI_image_folder, cand, rel)
                if os.path.exists(full):
                    return full
            return None

        def _format_image_caption(p: dict) -> str:
            pdf = p.get("pdf_name") or p.get("pdf") or ""
            page = p.get("page_name") or p.get("page") or ""
            head = " / ".join(x for x in [pdf, page] if x)
            title = (p.get("title") or p.get("image_title") or p.get("fig_title") or "").strip()
            content = (
                p.get("content") or p.get("desc") or p.get("caption") or p.get("summary")
                or p.get("ocr") or p.get("ocr_text") or p.get("image_desc") or ""
            ).strip()
            if len(content) > 240:
                content = content[:240].rstrip() + "…"
            line1 = head if not title else (f"{head} • {title}" if head else title)
            return (line1 + ("\n" + content if content else "")).strip() or "(image)"

        def _image_content_only(p: dict) -> str:
            content = (
                p.get("content") or p.get("desc") or p.get("caption") or p.get("summary")
                or p.get("ocr") or p.get("ocr_text") or p.get("image_desc") or ""
            ).strip()
            return (content[:500].rstrip() + "…") if len(content) > 500 else content

        def _content_via_lookup(img_path: str, pdf_base: str | None) -> str:
            fname = os.path.basename((img_path or "").replace("\\", "/"))
            if not fname:
                return ""
            try:
                pts = _flatten_points(app.Q_AI_search.retrival(fname) or [])
            except Exception as e:
                log.warning(f"content lookup 檢索失敗：{e}")
                pts = []

            def _match(p) -> bool:
                if (p.get("type") or "").lower() != "image":
                    return False
                if pdf_base and pdf_base != "不指定":
                    if (p.get("pdf_name") or p.get("pdf") or "") != pdf_base:
                        return False
                rel = (p.get("path") or "").replace("\\", "/")
                return os.path.basename(rel) == fname or ("img/" in rel and rel.split("img/", 1)[-1].endswith(fname))

            for p in pts:
                if _match(p):
                    return _image_content_only(p)
            for p in pts:
                if (p.get("type") or "").lower() == "image":
                    if (not pdf_base) or (pdf_base == "不指定") or (
                        (p.get("pdf_name") or p.get("pdf") or "") == pdf_base
                    ):
                        return _image_content_only(p)
            return ""

        def _augment_gallery_with_captions(query: str | None, pdf_base: str | None, raw_gallery):
            if not raw_gallery:
                return None, ""
            try:
                pts = _flatten_points(app.Q_AI_search.retrival((query or "").strip()) or [])
            except Exception as e:
                log.warning(f"augment captions: 檢索失敗：{e}")
                pts = []

            cap_map = {}
            for p in pts:
                if (p.get("type") or "").lower() != "image":
                    continue
                if pdf_base and pdf_base != "不指定":
                    if (p.get("pdf_name") or p.get("pdf") or "") != pdf_base:
                        continue
                full = _resolve_image_fullpath(p)
                rel = (p.get("path") or "").replace("\\", "/")
                base = os.path.basename(rel or (full or "")) if (rel or full) else ""
                cap = _format_image_caption(p)
                keys = set()
                if full:
                    keys.add(full)
                    keys.add(os.path.basename(full))
                if rel:
                    keys.add(rel)
                    if "img/" in rel:
                        keys.add(rel.split("img/", 1)[-1])
                if base:
                    keys.add(base)
                for k in keys:
                    if k:
                        cap_map[k] = cap

            gallery, seen = [], set()

            def _dedup_key(pth: str) -> str:
                pth = (pth or "").replace("\\", "/")
                return pth.split("img/", 1)[-1] if "img/" in pth else os.path.basename(pth)

            for item in (raw_gallery or []):
                img_path = item[0] if isinstance(item, (list, tuple)) else item
                old_cap = (item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else "")
                dk = _dedup_key(img_path)
                if dk in seen:
                    continue
                seen.add(dk)
                k = img_path.replace("\\", "/")
                cap = (
                    cap_map.get(k)
                    or cap_map.get(os.path.basename(k))
                    or (cap_map.get(k.split("img/", 1)[-1]) if "img/" in k else None)
                    or old_cap
                    or ""
                )
                if not cap:
                    cap = _content_via_lookup(img_path, pdf_base)
                gallery.append((img_path, cap))

            parts = []
            for pth, cap_for_card in gallery:
                content = _content_via_lookup(pth, pdf_base)
                if not content:
                    lines = (cap_for_card or "").splitlines()
                    content = ("\n".join(lines[1:])).strip() if len(lines) > 1 else ""
                parts.append(f"{content or '(無內容)'}\n\n---")
            md = "\n".join(parts)
            return gallery, md

        # ========== Tab1 ==========
        with gr.Tab("DB Retrival"):
            with gr.Row():
                with gr.Column(scale=1):
                    tab1_pdf_dropdown = gr.Dropdown(label="搜尋的 PDF 檔名", value="不指定", choices=app.pdf_list, interactive=True)
                    tab1_mode_dd = gr.Dropdown(label="搜尋模式", value="混合（文+圖）",
                                               choices=["混合（文+圖）", "文搜文", "文搜圖", "圖搜文", "圖搜圖"], interactive=True)
                    tab1_input_text = gr.Textbox(value=None, label="請輸入要搜尋的內容（可留空，若使用圖片）", submit_btn="➣")
                    tab1_input_image = gr.Image(label="上傳圖片（可留白，若使用文字）", type="filepath")
                    tab1_search_btn = gr.Button("Search")
                    tab1_result_img = gr.Gallery(label="圖片結果", value=None, preview=True)
                    tab1_result_img_captions = gr.Markdown(label="圖片說明", value="")
                with gr.Column(scale=2):
                    tab1_result_markdown = gr.Markdown(value=app.welcome_msg["tab1_result_markdown"], show_copy_button=True)
                    gr.Markdown("---")
                    gr.Markdown("### 問答歷史（當前工作階段）")
                    qa_history_state = gr.State([])
                    qa_chat = gr.Chatbot(label="問答歷史", height=260, type="messages")

        def _append_history(hist, q, a):
            hist = (hist or []) + [(q, a)]
            try:
                os.makedirs(os.path.dirname(app.history_file), exist_ok=True)
                with open(app.history_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"q": q, "a": a}, ensure_ascii=False) + "\n")
            except Exception as e:
                log.warning(f"寫入歷史失敗：{e}")
            return hist

        def _hist_to_msgs(hist):
            msgs = []
            for q, a in (hist or []):
                if q:
                    msgs.append({"role": "user", "content": q})
                if a:
                    msgs.append({"role": "assistant", "content": a})
            return msgs

        def handle_tab1_retrival(search_text, selected_pdf, mode, image_path, hist):
            pdf_base = selected_pdf or "不指定"
            q = (search_text or "").strip()

            if mode == "混合（文+圖）":
                if not (q or image_path):
                    a = "（請輸入文字或上傳圖片）"
                    hist = _append_history(hist, q or "(空)", a)
                    return {tab1_input_text: "", tab1_result_img: None, tab1_result_img_captions: "",
                            tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}
                res = app.agent_tools["search_both_ui"].invoke(
                    {"query": q or None, "image_path": image_path or None, "pdf_base": pdf_base, "top_k_each": 5}
                )
                a = res.get("tab1_result_markdown", "")
                query_for_caption = q or None
                if (not q) and image_path:
                    try:
                        raw_q = app.agent_tools["image_to_text"].invoke({"image_path": image_path, "pdf_base": pdf_base, "top_k": 3}) or {}
                        query_for_caption = (raw_q.get("query") or "").strip() or None
                    except Exception as e:
                        log.warning(f"混合模式補 query 失敗：{e}")
                        query_for_caption = None
                gallery, md = _augment_gallery_with_captions(query_for_caption, pdf_base, res.get("tab1_result_img"))
                hist = _append_history(hist, q or "(圖查詢)", a)
                return {tab1_input_text: "", tab1_result_img: gallery, tab1_result_img_captions: md,
                        tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

            if mode == "文搜文":
                res = app.agent_tools["text_to_text_ui"].invoke({"query": q, "pdf_base": pdf_base, "top_k": 5})
                a = res.get("tab1_result_markdown", "")
                gallery, md = _augment_gallery_with_captions(q, pdf_base, res.get("tab1_result_img"))
                hist = _append_history(hist, q or "(空)", a)
                return {tab1_input_text: "", tab1_result_img: gallery, tab1_result_img_captions: md,
                        tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

            if mode == "文搜圖":
                if not q:
                    a = "（請輸入文字）"
                    hist = _append_history(hist, "(空)", a)
                    return {tab1_input_text: "", tab1_result_img: None, tab1_result_img_captions: "",
                            tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}
                res = app.agent_tools["text_to_image_ui"].invoke({"query": q, "pdf_base": pdf_base, "top_k": 5})
                a = res.get("tab1_result_markdown", "")
                gallery, md = _augment_gallery_with_captions(q, pdf_base, res.get("tab1_result_img"))
                hist = _append_history(hist, q, a)
                return {tab1_input_text: "", tab1_result_img: gallery, tab1_result_img_captions: md,
                        tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

            if not image_path:
                a = "（請上傳圖片）"
                hist = _append_history(hist, q or "(空)", a)
                return {tab1_input_text: "", tab1_result_img: None, tab1_result_img_captions: "",
                        tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

            if mode == "圖搜文":
                raw = app.agent_tools["image_to_text"].invoke({"image_path": image_path, "pdf_base": pdf_base, "top_k": 5})
                q2 = raw.get("query", "")
                res = app.agent_tools["text_to_text_ui"].invoke({"query": q2, "pdf_base": pdf_base, "top_k": 5})
                a = f"**實際查詢（圖→文）**：{q2}\n\n" + (res.get("tab1_result_markdown", "") or "")
                gallery, md = _augment_gallery_with_captions(q2, pdf_base, res.get("tab1_result_img"))
                hist = _append_history(hist, q or "(圖查詢)", a)
                return {tab1_input_text: "", tab1_result_img: gallery, tab1_result_img_captions: md,
                        tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

            raw = app.agent_tools["image_to_image"].invoke({"image_path": image_path, "pdf_base": pdf_base, "top_k": 5})
            q2 = raw.get("query", "")
            res = app.agent_tools["text_to_image_ui"].invoke({"query": q2, "pdf_base": pdf_base, "top_k": 5})
            a = f"**實際查詢（圖→文）**：{q2}\n\n" + (res.get("tab1_result_markdown", "") or "")
            gallery, md = _augment_gallery_with_captions(q2, pdf_base, res.get("tab1_result_img"))
            hist = _append_history(hist, q or "(圖查詢)", a)
            return {tab1_input_text: "", tab1_result_img: gallery, tab1_result_img_captions: md,
                    tab1_result_markdown: a, qa_history_state: hist, qa_chat: _hist_to_msgs(hist)}

        tab1_input_text.submit(fn=handle_tab1_retrival,
                               inputs=[tab1_input_text, tab1_pdf_dropdown, tab1_mode_dd, tab1_input_image, qa_history_state],
                               outputs=[tab1_input_text, tab1_result_img, tab1_result_img_captions, tab1_result_markdown, qa_history_state, qa_chat])
        tab1_search_btn.click(fn=handle_tab1_retrival,
                              inputs=[tab1_input_text, tab1_pdf_dropdown, tab1_mode_dd, tab1_input_image, qa_history_state],
                              outputs=[tab1_input_text, tab1_result_img, tab1_result_img_captions, tab1_result_markdown, qa_history_state, qa_chat])

        # ========== Tab2：Chatbot ==========
        with gr.Tab("Chatbot"):
            with gr.Row():
                # 左欄：分頁圖片檢視器（一次一張）
                with gr.Column(scale=1):
                    tab2_img = gr.Image(label="圖片", value=None, visible=False, interactive=False)
                    tab2_img_caption = gr.Markdown(label="圖片說明", value="", visible=False)
                    with gr.Row():
                        tab2_prev_btn = gr.Button("⬅ 上一張", visible=False)
                        tab2_next_btn = gr.Button("下一張 ➡", visible=False)
                    tab2_page_info = gr.Markdown(value="", visible=False)

                # 右欄：聊天 +（按鈕）+ 狀態 + 檢索結果分頁 + workflow
                with gr.Column(scale=2):
                    model_badge = gr.Markdown(value=f"** 目前模型：{getattr(app, 'active_llm_profile', 'Chatbot')}**")
                    tab2_chatbot = gr.Chatbot(label=getattr(app, "active_llm_profile", "Chatbot"),
                                              type="messages", elem_classes=["custom-chatbot"], height=500)
                    tab2_chatbox = gr.Textbox(placeholder="輸入訊息…", lines=1, autofocus=True, submit_btn="➣", show_label=False, interactive=True)
                    # 允許上傳圖片（可留白）
                    tab2_wf_next_btn = gr.Button(value="下一階段（再顯示 3 個步驟）", visible=False)
                    tab2_input_image = gr.Image(label="上傳圖片（可留白）", type="filepath", interactive=True)

                    

                    # 狀態列
                    tab2_status = gr.Markdown(value="", visible=False)

                    # 右欄：檢索結果分頁檢視器（Top-K 一次顯示一則）
                    gr.Markdown("---")
                    tab2_res_title = gr.Markdown(value="", visible=False)   # e.g., "檢索結果 1 / K"
                    tab2_res_body = gr.Markdown(value="", visible=False)    # 片段內容 + 來源
                    with gr.Row():
                        tab2_res_prev = gr.Button("⬅ 上一則", visible=False)
                        tab2_res_next = gr.Button("下一則 ➡", visible=False)

            # 左欄圖片狀態
            tab2_img_state = gr.State({"items": [], "idx": 0})
            # 右欄 workflow 狀態
            tab2_wf_state = gr.State({"payload": None, "visible": 0})
            # 右欄 檢索結果分頁狀態
            tab2_res_state = gr.State({"items": [], "idx": 0})

        # —— Workflow 工具 —— #
        def _is_workflow_point(p: dict) -> bool:
            t = (p.get("type") or "").lower()
            return t in ("workflows", "workflow")

        def _workflow_name(p: dict) -> str:
            return (p.get("title") or p.get("doc_name") or p.get("name") or "").strip()

        def _workflow_steps(p: dict):
            steps = p.get("steps") or []
            return steps if isinstance(steps, list) else []

        def _step_images(step: dict):
            imgs = []
            for r in (step.get("images") or []):
                imgs.append(r)
            for r in (step.get("photo_paths") or []):
                if r not in imgs:
                    imgs.append(r)
            return imgs

        def _step_caption_text(step: dict) -> str:
            pd = step.get("photo_description")
            if isinstance(pd, str):
                pd_text = pd.strip()
            elif isinstance(pd, list):
                pd_text = "；".join(
                    (i.get("description") or "").strip()
                    for i in pd if isinstance(i, dict) and (i.get("description") or "").strip()
                )
            else:
                pd_text = ""
            if (not pd_text) and isinstance(step.get("images_caption"), str):
                pd_text = step["images_caption"].strip()
            return pd_text

        def _render_steps_as_message(payload: dict, start_idx: int, count: int) -> str:
            steps = _workflow_steps(payload)
            total = len(steps)
            end_idx = min(start_idx + count, total)
            lines = []
            for s in steps[start_idx:end_idx]:
                idx = s.get("index")
                content = (s.get("content") or "").strip()
                pd_text = _step_caption_text(s)
                refs = s.get("references") or []
                refs_text = "；".join(
                    " / ".join(
                        str(x) for x in [
                            r.get("doc"),
                            f"§{r.get('section')}" if r.get('section') else None,
                            f"p.{r.get('page')}" if r.get('page') else None,
                        ] if x
                    )
                    for r in refs if isinstance(r, dict)
                )
                block = [f"**步驟 {idx if idx is not None else ''}**", content]
                if pd_text: block.append(f"> 圖說：{pd_text}")
                if refs_text: block.append(f"> 參考：{refs_text}")
                lines.append("\n\n".join(block))
            title = _workflow_name(payload) or payload.get("title") or "工作流程"
            head = f"### {title}（{end_idx}/{total}）"
            return head + "\n\n" + "\n\n---\n\n".join(lines)

        # —— 左欄分頁圖片檢視器 —— #
        def _build_img_caption_md(path: str, raw_cap: str) -> str:
            base = os.path.basename(path or "")
            lines = (raw_cap or "").splitlines()
            main = ("\n".join(lines[1:])).strip() if len(lines) > 1 else (raw_cap or "")
            head = f"**{base}**"
            return (head + ("\n\n" + main if main else "")).strip()

        def _render_img_view(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            n = len(items)
            if not items:
                return (
                    gr.update(value=None, visible=False),   # tab2_img
                    gr.update(value="", visible=False),     # tab2_img_caption
                    gr.update(visible=False),               # prev
                    gr.update(visible=False),               # next
                    gr.update(value="", visible=False),     # page_info
                    state,
                )
            idx = max(0, min(idx, n - 1))
            img_path, cap = items[idx]
            caption_md = _build_img_caption_md(img_path, cap)
            page = f"頁面：{idx + 1} / {n}"
            return (
                gr.update(value=img_path, visible=True),
                gr.update(value=caption_md, visible=True),
                gr.update(visible=True, interactive=True),
                gr.update(visible=True, interactive=True),
                gr.update(value=page, visible=True),
                {"items": items, "idx": idx},
            )

        def tab2_prev_image(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            if not items:
                return _render_img_view(state)
            idx = (idx - 1) % len(items)
            return _render_img_view({"items": items, "idx": idx})

        def tab2_next_image(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            if not items:
                return _render_img_view(state)
            idx = (idx + 1) % len(items)
            return _render_img_view({"items": items, "idx": idx})

        tab2_prev_btn.click(fn=tab2_prev_image, inputs=[tab2_img_state],
                            outputs=[tab2_img, tab2_img_caption, tab2_prev_btn, tab2_next_btn, tab2_page_info, tab2_img_state])
        tab2_next_btn.click(fn=tab2_next_image, inputs=[tab2_img_state],
                            outputs=[tab2_img, tab2_img_caption, tab2_prev_btn, tab2_next_btn, tab2_page_info, tab2_img_state])

        # —— 右欄 檢索結果分頁檢視器 —— #
        def _render_res_page(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            n = len(items)
            if not items:
                return (
                    gr.update(value="", visible=False),   # title
                    gr.update(value="", visible=False),   # body
                    gr.update(visible=False),             # prev
                    gr.update(visible=False),             # next
                    state,
                )
            idx = max(0, min(idx, n - 1))
            it = items[idx]  # {"title":..., "snippet":..., "source":...}
            title_md = f"**檢索結果 {idx+1} / {n}**" + (f"　•　{it.get('title','')}" if it.get('title') else "")
            src = it.get("source")
            body = it.get("snippet","").strip()
            if src:
                body = body + f"\n\n> 來源：{src}"
            return (
                gr.update(value=title_md, visible=True),
                gr.update(value=body or "(無內容)", visible=True),
                gr.update(visible=True, interactive=True),
                gr.update(visible=True, interactive=True),
                {"items": items, "idx": idx},
            )

        def tab2_res_prev_page(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            if not items:
                return _render_res_page(state)
            idx = (idx - 1) % len(items)
            return _render_res_page({"items": items, "idx": idx})

        def tab2_res_next_page(state: dict):
            items = state.get("items") or []
            idx = int(state.get("idx") or 0)
            if not items:
                return _render_res_page(state)
            idx = (idx + 1) % len(items)
            return _render_res_page({"items": items, "idx": idx})

        tab2_res_prev.click(fn=tab2_res_prev_page, inputs=[tab2_res_state],
                            outputs=[tab2_res_title, tab2_res_body, tab2_res_prev, tab2_res_next, tab2_res_state])
        tab2_res_next.click(fn=tab2_res_next_page, inputs=[tab2_res_state],
                            outputs=[tab2_res_title, tab2_res_body, tab2_res_prev, tab2_res_next, tab2_res_state])

        # —— Tab2：下一階段（把接續步驟追加到聊天）—— #
        def _render_steps_message(payload: dict, visible: int, count: int):
            return _render_steps_as_message(payload, visible, count)

        def tab2_next_stage(chat_history, state):
            if not state or not state.get("payload"):
                return chat_history, state, gr.update(visible=False)
            payload = state["payload"]
            visible = int(state.get("visible") or 0)
            steps = _workflow_steps(payload)
            total = len(steps)
            if visible >= total:
                return chat_history, state, gr.update(visible=False)

            msg = _render_steps_message(payload, visible, 3)
            chat_history = (chat_history or []) + [{"role": "assistant", "content": msg}]
            visible = min(visible + 3, total)
            state = {"payload": payload, "visible": visible}
            has_more = visible < total
            return chat_history, state, gr.update(visible=has_more)

        tab2_wf_next_btn.click(
            fn=tab2_next_stage,
            inputs=[tab2_chatbot, tab2_wf_state],
            outputs=[tab2_chatbot, tab2_wf_state, tab2_wf_next_btn],
        )
###########################################################################################################################################################################
###########################################################################################################################################################################
###########################################################################################################################################################################
            # —— Tab2：Chatbot 主流程 —— #
    def bot_reply(user_message, image_path, history):
        """
        強化版 bot_reply（可直接覆蓋）：
        - 支援「指定手冊 + 指定頁」與「該頁的圖片」查詢
        例：「Nexda PVD 操作手冊 第七十頁」、「Nexda PVD 操作手冊第70頁的圖片」
        - 先以 filter-only 精準命中 page，再以寬抓 type=image + Python 端比對 page_name 取該頁圖片
        - 對「圖片/截圖/figure」等意圖詞做清理，避免誤併入 pdf_name
        - 命中該頁但無文字 → 保底回覆，不再出現「片段不足」
        - UI 與 yield 參數順序維持原樣
        """
        import time, os, re
        from typing import Optional, Tuple, List, Dict, Any
        from qdrant_client.http import models as qm

        start = time.time()

        # ============= 小工具：Qdrant scroll（filter-only） =============
        def _scroll_points(q_filter: qm.Filter, limit: int = 10):
            try:
                res = app.Q_AI_search.Qdrant_client.scroll(
                    collection_name=app.Q_AI_search.COLLECTION_NAME,
                    scroll_filter=q_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
                pts = res[0] if isinstance(res, tuple) else (res.points if hasattr(res, "points") else [])
                return pts or []
            except Exception as e:
                log.warning(f"scroll failed: {e}")
                return []

        # ============= 工具：數字與頁碼解析 =============
        def _to_halfwidth_num(s: str) -> str:
            return s.translate(str.maketrans("０１２３４５６７８９", "0123456789"))

        _CN_MAP = {"零":0,"〇":0,"○":0,"一":1,"二":2,"兩":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9}
        _UNIT = {"十":10,"百":100,"千":1000,"萬":10000}

        def _cn_to_int(txt: str) -> Optional[int]:
            txt = txt.strip()
            if not txt:
                return None
            if re.fullmatch(r"\d{1,5}", _to_halfwidth_num(txt)):
                return int(_to_halfwidth_num(txt))
            total, num, unit_hit = 0, 0, False
            i = 0
            while i < len(txt):
                ch = txt[i]
                if ch in _CN_MAP:
                    num = _CN_MAP[ch]; i += 1
                elif ch in _UNIT:
                    u = _UNIT[ch]; unit_hit = True
                    if num == 0: num = 1
                    total += num * u; num = 0; i += 1
                else:
                    return None
            total += num
            return total if (unit_hit or total > 0) else None

        def _parse_manual_and_page(user_q: str) -> Tuple[Optional[str], Optional[int], Optional[str], bool]:
            """
            回傳：(manual_kw_raw, page_no, raw_cn_phrase, want_images)
            want_images 依輸入是否帶「圖片/截圖/figure」等字樣推斷
            """
            if not user_q:
                return None, None, None, False
            s = user_q.strip()

            # 圖片意圖偵測
            want_images = bool(re.search(r"(圖片|之圖|圖示|截圖|照片|image|images|figure|fig\.?|picture|pic|screenshot)", s, re.IGNORECASE))

            # 1) 第…頁
            m = re.search(r"第\s*([一二三四五六七八九十百千萬零〇○兩\d０-９]+)\s*頁", s, flags=re.IGNORECASE)
            if m:
                raw_num = _to_halfwidth_num(m.group(1))
                page = _cn_to_int(raw_num)
                if page:
                    man = (s[:m.start()] + " " + s[m.end():]).strip()
                    man = re.sub(r"(介紹|解釋|我要看|幫我找|請幫我找|open|打開|看一下|到|的|之|在)", " ", man)
                    man = re.sub(r"\s{2,}", " ", man).strip() or None
                    return man, page, f"第{m.group(1)}頁", want_images

            # 2) page / p.
            m = re.search(r"(?:page|p\.?)\s*([0-9０-９]{1,5})", s, flags=re.IGNORECASE)
            if m:
                page = int(_to_halfwidth_num(m.group(1)))
                man = (s[:m.start()] + " " + s[m.end():]).strip()
                man = re.sub(r"(介紹|解釋|我要看|幫我找|請幫我找|open|打開|看一下|到|的|之|在)", " ", man)
                man = re.sub(r"\s{2,}", " ", man).strip() or None
                return man, page, None, want_images

            # 3) 裸「第…」在句尾
            m = re.search(r"第\s*([一二三四五六七八九十百千萬零〇○兩\d０-９]+)\s*$", s)
            if m:
                page = _cn_to_int(_to_halfwidth_num(m.group(1)))
                if page:
                    man = s[:m.start()].strip() or None
                    return man, page, f"第{m.group(1)}頁", want_images

            return None, None, None, want_images

        def _sanitize_manual_kw(s: Optional[str]) -> Optional[str]:
                    if not s:
                        return None
                    # 1. 去除常見的圖片關鍵字
                    tokens = [
                        "圖片","之圖","圖示","圖面","截圖","照片",
                        "image","images","figure","fig.","fig","picture","pic","screenshot"
                    ]
                    out = s
                    for t in tokens:
                        out = out.replace(t, " ")
                    
                    # 2. (新增) 去除口語雜訊、介詞、動詞
                    # 注意：把 "製成" 這種錯字保留，交給後面搜尋處理，但 "說明"、"手冊" 這種通用詞可以視情況保留或移除
                    # 這裡採取較積極的清理
                    noise_patterns = r"(介紹|解釋|說明|的|之|在|我要看|幫我找|請幫我找|打開|open|關於|至於|那個|跟我|告訴我|查詢|搜尋|search|show|me)"
                    out = re.sub(noise_patterns, " ", out, flags=re.IGNORECASE)
                    
                    # 3. 去除多餘空白
                    out = re.sub(r"\s{2,}", " ", out).strip()
                    return out or None

        def _extract_page_no(pay: dict) -> Optional[int]:
            pn = str(pay.get("page_name") or "")
            pn = _to_halfwidth_num(pn)
            m = re.search(r"(?<!\d)(\d{1,4})(?!\d)", pn)
            return int(m.group(1)) if m else None
        
        def _resolve_target_pdfs(manual_kw: str, top_k: int = 3) -> List[str]:
                    """
                    (狙擊版) 解決「高頻詞 (PVD) 淹沒 低頻詞 (Skytech)」的問題
                    策略：
                    1. 將關鍵字拆解為 token，優先搜尋「長單字」（通常由長單字決定獨特性）。
                    2. 獨立對每個長單字進行 Scroll 搜尋，確保稀有文件被撈進候選池。
                    3. 最後依據命中次數與重疊度重排序。
                    """
                    if not manual_kw:
                        return []
                    
                    # 候選池：{pdf_name: score}
                    candidates = {} 

                    # 輔助：安全取得 payload
                    def _get_pay(pt):
                        if isinstance(pt, dict): return pt.get("payload") or {}
                        return getattr(pt, "payload", {}) or {}

                    # 1. 拆解 Token 並依長度排序 (長的排前面：Preclean > Skytech > PVD)
                    # 過濾掉太短的單字 (<=1)
                    raw_tokens = [t for t in re.split(r"[\s\-_]+", manual_kw) if len(t) > 1]
                    # 去重但保留順序的技巧
                    tokens = list(dict.fromkeys(raw_tokens))
                    # 依長度降序排序
                    tokens.sort(key=len, reverse=True)

                    print(f"DEBUG: Token 拆解排序: {tokens}")

                    # 2. 針對前 3 個「長單字」分別進行精確搜尋 (The Sniper Approach)
                    # 這樣就算 "PVD" 有一萬筆，我們搜 "Skytech" 時也能撈到那僅有的幾筆
                    for token in tokens[:3]: 
                        try:
                            scroll_filter = qm.Filter(must=[
                                qm.FieldCondition(key="pdf_name", match=qm.MatchText(text=token))
                            ])
                            # 每個單字只抓 20 筆就夠了，精準打擊
                            hits = _scroll_points(scroll_filter, limit=20)
                            for pt in hits:
                                pay = _get_pay(pt)
                                p_name = pay.get("pdf_name") or pay.get("pdf")
                                if p_name:
                                    # 基礎分：長度越長，單字權重越高 (len * 0.5)
                                    # Preclean(8) -> +4分, Skytech(7) -> +3.5分, PVD(3) -> +1.5分
                                    score = len(token) * 0.5
                                    candidates[p_name] = candidates.get(p_name, 0.0) + score
                        except Exception:
                            pass

                    # 3. (保底) 原始整句搜尋 (The Shotgun Approach)
                    # 以防 token 切分切壞了，還是保留原本的整句搜尋
                    try:
                        scroll_filter = qm.Filter(must=[
                            qm.FieldCondition(key="pdf_name", match=qm.MatchText(text=manual_kw))
                        ])
                        hits = _scroll_points(scroll_filter, limit=30)
                        for pt in hits:
                            pay = _get_pay(pt)
                            p_name = pay.get("pdf_name") or pay.get("pdf")
                            if p_name:
                                candidates[p_name] = candidates.get(p_name, 0.0) + 1.0
                    except Exception:
                        pass

                    # 4. 向量搜尋 (Vector Search)
                    try:
                        vec_hits = _search(manual_kw, top_k=10)
                        for pt in vec_hits:
                            pay = _get_pay(pt)
                            # 這裡也要防呆
                            raw_score = pt.get("score") if isinstance(pt, dict) else getattr(pt, "score", 0.5)
                            score = float(raw_score or 0.5)
                            
                            p_name = pay.get("pdf_name") or pay.get("pdf")
                            if p_name:
                                candidates[p_name] = candidates.get(p_name, 0.0) + score
                    except Exception as e:
                        pass

                    # 5. 重排序 (Re-ranking)
                    final_scores = []
                    manual_kw_lower = manual_kw.lower()
                    
                    for name, base_score in candidates.items():
                        name_lower = name.lower()
                        final_score = base_score
                        
                        # 額外獎勵：如果檔名包含了使用者輸入的所有 token，分數加倍
                        # 這能區分 "Skytech PVD" vs "Nexda PVD"
                        match_count = 0
                        for t in tokens:
                            if t.lower() in name_lower:
                                match_count += 1
                                # 再次依照長度加分，確保 "Skytech" 命中的價值高於 "PVD"
                                final_score += len(t) * 0.2
                        
                        final_scores.append((final_score, name))
                    
                    # 排序
                    final_scores.sort(key=lambda x: x[0], reverse=True)
                    
                    # Debug
                    top_debug = [(name, round(sc, 2)) for sc, name in final_scores[:top_k]]
                    print(f"DEBUG: '{manual_kw}' 解析檔名結果: {top_debug}")
                    
                    return [name for sc, name in final_scores[:top_k]]

        # ============= 擴充：精準抓「某手冊某頁」 + 該頁圖片 =============
        def _fetch_page_hits(manual_kw: Optional[str], page_no: int, limit=10, raw_cn_page_str: Optional[str]=None) -> List[Dict[str, Any]]:
                    print(f"--- 開始搜尋：[{manual_kw}] 第 {page_no} 頁 ---")
                    
                    # 1. 解析目標 PDF (Fuzzy -> Exact)
                    target_pdfs = []
                    if manual_kw:
                        target_pdfs = _resolve_target_pdfs(manual_kw, top_k=3)
                        # 如果解析失敗（例如資料庫真的沒這本），就把原始關鍵字當作備案
                        if not target_pdfs: 
                            target_pdfs = [manual_kw]
                    
                    # 2. 準備 Filters
                    filter_candidates = []

                    # A計畫：如果有鎖定 PDF，用「精確檔名」+「頁碼」
                    for pdf in target_pdfs:
                        # 針對 int 格式頁碼
                        filter_candidates.append(qm.Filter(must=[
                            qm.FieldCondition(key="type", match=qm.MatchValue(value="page")),
                            qm.FieldCondition(key="pdf_name", match=qm.MatchValue(value=pdf)), # 精確比對檔名
                            qm.FieldCondition(key="page_name", match=qm.MatchValue(value=page_no))
                        ]))
                        # 針對 string 格式頁碼 ("70")
                        filter_candidates.append(qm.Filter(must=[
                            qm.FieldCondition(key="type", match=qm.MatchValue(value="page")),
                            qm.FieldCondition(key="pdf_name", match=qm.MatchValue(value=pdf)),
                            qm.FieldCondition(key="page_name", match=qm.MatchValue(value=str(page_no)))
                        ]))

                    # B計畫：保底搜尋 (如果沒指定手冊，或上面的搜尋失敗)
                    fallback_pats = [str(page_no), f"Page {page_no}", f"p. {page_no}"]
                    if raw_cn_page_str: fallback_pats.append(raw_cn_page_str)
                    
                    for pat in fallback_pats:
                        must = [
                            qm.FieldCondition(key="type", match=qm.MatchValue(value="page")),
                            qm.FieldCondition(key="page_name", match=qm.MatchText(text=pat)) # 頁碼用文本搜
                        ]
                        # 如果有 manual_kw 但在 A計畫沒找到，這裡嘗試用 MatchText 寬鬆匹配檔名
                        if manual_kw and not target_pdfs:
                            must.append(qm.FieldCondition(key="pdf_name", match=qm.MatchText(text=manual_kw)))
                        
                        filter_candidates.append(qm.Filter(must=must))

                    # 3. 執行搜尋
                    seen, hits = set(), []
                    for flt in filter_candidates:
                        if len(hits) >= limit: break
                        
                        pts = _scroll_points(flt, limit=limit)
                        for pt in pts:
                            pay = pt.payload or {}
                            
                            # Python 端雙重確認頁碼正確
                            if _extract_page_no(pay) != page_no:
                                continue
                                
                            key = (pay.get("pdf_name"), pay.get("page_name"), pay.get("path"))
                            if key in seen: continue
                            seen.add(key)
                            
                            snippet = (pay.get("content") or pay.get("text") or pay.get("title") or "").strip()
                            if not snippet:
                                snippet = f"【直連頁】{pay.get('pdf_name','')} {pay.get('page_name','')}"
                                
                            hits.append({
                                "id": getattr(pt, "id", None),
                                "score": 1.0, 
                                "payload": pay,
                                "source": (f"（{pay.get('pdf_name','')} {pay.get('page_name','')}）").strip("（）"),
                                "snippet": snippet
                            })
                    
                    print(f"DEBUG: 最終命中筆數: {len(hits)}")
                    return hits

        def _fetch_images_for_page(manual_kw: Optional[str], page_no: int, limit=256) -> List[Dict[str, Any]]:
                    imgs, seen = [], set()

                    # 1. 解析目標 PDF
                    target_pdfs = []
                    if manual_kw:
                        target_pdfs = _resolve_target_pdfs(manual_kw, top_k=3)
                    
                    def _collect(pts):
                        for pt in pts or []:
                            pay = pt.payload or {}
                            if _extract_page_no(pay) != page_no: continue
                            key = (pay.get("pdf_name"), pay.get("page_name"), pay.get("path"))
                            if key in seen: continue
                            seen.add(key)
                            imgs.append({"payload": pay})

                    # 策略 A: 用解析出來的「完整檔名」去抓圖 (最準)
                    if target_pdfs:
                        for pdf in target_pdfs:
                            must = [
                                qm.FieldCondition(key="type", match=qm.MatchValue(value="image")),
                                qm.FieldCondition(key="pdf_name", match=qm.MatchValue(value=pdf)) # 強制指定檔名
                            ]
                            pts = _scroll_points(qm.Filter(must=must), limit=limit)
                            _collect(pts)
                    
                    # 策略 B: 沒抓到或沒指定，退回原本邏輯
                    if not imgs:
                        base_must = [qm.FieldCondition(key="type", match=qm.MatchValue(value="image"))]
                        # 只有在沒找到 target_pdfs 時才用 manual_kw 模糊濾
                        if manual_kw and not target_pdfs:
                            base_must.append(qm.FieldCondition(key="pdf_name", match=qm.MatchText(text=manual_kw)))
                        pts = _scroll_points(qm.Filter(must=base_must), limit=limit)
                        _collect(pts)
                        
                    return imgs

        def _src(pay: dict) -> str:
            pdf = pay.get("pdf_name") or pay.get("pdf") or ""
            page = pay.get("page_name") or pay.get("page") or ""
            return f"（{pdf} {page}）".strip() if (pdf or page) else ""

        # ============= (0) 記錄使用者訊息（保留原樣） =============
        user_note = user_message or ""
        if image_path:
            user_note = (user_note + ("\n（已附圖）" if user_note else "（已附圖）")).strip()
        history = (history or []) + [{"role": "user", "content": user_note}]

        # ============= (0.1) 初始 UI：清空 / 待命（保留原樣） =============
        yield (
            history, "",
            # 左：圖片分頁
            gr.update(value=None, visible=False),  # img
            gr.update(value="", visible=False),    # caption
            gr.update(visible=False),              # prev
            gr.update(visible=False),              # next
            gr.update(value="", visible=False),    # page
            {"items": [], "idx": 0},               # img_state
            # 右：狀態列 + 檢索結果分頁 + workflow
            gr.update(value="🔎 Searching knowledge base…", visible=True),
            # 檢索結果分頁先隱藏
            gr.update(value="", visible=False),    # res_title
            gr.update(value="", visible=False),    # res_body
            gr.update(visible=False),              # res_prev
            gr.update(visible=False),              # res_next
            {"items": [], "idx": 0},               # res_state
            # workflow
            {"payload": None, "visible": 0},       # wf_state
            gr.update(visible=False),              # wf_next_btn
        )

        # ============= (1) 檢索：文字 +（可選）以圖生文後再檢索 =============
        def _search(query: str, *, flt: dict | None = None, top_k: int = 12):
            try:
                res = app.Q_AI_search.retrival(
                    query,
                    filters=flt,
                    top_k=top_k,            # 超取：後面要混排與去重
                    overfetch_ratio=3.0,
                    hnsw_ef=256,
                    exact=False,
                )
                # retrival 可能回 None；用 or [] 做回退
                return res or []
            except Exception as e:
                log.warning(f"bot_reply: Qdrant 檢索失敗：{e}")
                return []


        points: List[Dict[str, Any]] = []
        if (user_message or "").strip():
            points = _search(user_message)

        # —— 指定手冊 + 指定頁：優先用精準 filter 通道命中，並抓該頁圖片 —— #
        manual_kw_raw, page_no, raw_cn_phrase, want_images = _parse_manual_and_page(user_message or "")
        manual_kw = _sanitize_manual_kw(manual_kw_raw)
        manual_page_hits: List[Dict[str, Any]] = []
        page_images: List[Dict[str, Any]] = []
        if page_no is not None:
            manual_page_hits = _fetch_page_hits(manual_kw, page_no, limit=12, raw_cn_page_str=raw_cn_phrase)
            
            page_images = _fetch_images_for_page(manual_kw, page_no, limit=256)

        # 置頂並去重（type, pdf_name, page_name, path）
        if manual_page_hits:
            merged: List[Dict[str, Any]] = []
            seen_keys = set()
            for it in (manual_page_hits + (points or [])):
                pay = it.get("payload") or {}
                key = (pay.get("type"), pay.get("pdf_name"), pay.get("page_name"), pay.get("path"))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(it)
            points = merged

        # 圖 → 文 → 再檢索（使用者上傳圖 → 以圖生文）
        q_img = None
        if image_path:
            try:
                raw = app.agent_tools["image_to_text"].invoke({
                    "image_path": image_path, "pdf_base": "不指定", "top_k": 5
                }) or {}
                q_img = (raw.get("query") or "").strip() or None
            except Exception as e:
                log.warning(f"image_to_text 失敗：{e}")
                q_img = None
        if q_img:
            points = (points or []) + _search(q_img)

        # ============= (2) workflow 命中（一般 → workflows-only → 名稱強比對） =============
        def _is_workflow_payload(p: dict) -> bool:
            pay = p.get("payload") if "payload" in p else p
            return (pay.get("type") or "").lower() in ("workflows", "workflow", "workflow_steps")

        def _workflow_steps(pay: dict) -> list:
            obj = pay.get("payload") if "payload" in pay else pay
            return obj.get("steps") or obj.get("workflow_steps") or []

        def _workflow_name(pay: dict) -> str:
            obj = pay.get("payload") if "payload" in pay else pay
            return obj.get("title") or obj.get("name") or ""

        def _pick_workflow(ps):
            for p in ps:
                if _is_workflow_payload(p) and _workflow_steps(p):
                    return p.get("payload") if "payload" in p else p
            return None

        wf_payload = _pick_workflow(points)
        if not wf_payload:
            wf_only = _search((user_message or q_img or ""), flt={"type": "workflows"})
            wf_payload = _pick_workflow(wf_only)
            if wf_only:
                points = (points or []) + wf_only

        if not wf_payload:
            q_norm = ((user_message or q_img or "")).strip().lower()
            for p in points:
                pay = p.get("payload") if "payload" in p else p
                name = (_workflow_name(pay) or "").lower()
                wid = str(pay.get("workflow_id") or "").lower()
                if (name and name in q_norm) or (wid and wid in q_norm) or (q_norm and q_norm == name):
                    if _workflow_steps(pay):
                        wf_payload = pay
                        break

        # ============= (3) 左欄圖片清單（該頁圖片優先 + datasheet 圖 + workflow 圖 + 上傳圖） =============
        def _dedup_key_from_payload(pay):
            rel = (pay.get("path") or "").replace("\\", "/")
            return rel.split("img/", 1)[-1] if "img/" in rel else os.path.basename(rel or "")

        def _safe_full_image(pay: dict) -> Optional[tuple]:
            full = _resolve_image_fullpath(pay)
            if not full:
                return None
            if not os.path.exists(full):
                log.warning(f"image file not found: {full} (path in payload={pay.get('path')})")
                return None
            caption = _format_image_caption(pay)
            return (full, caption)

        image_cards, seen_img_keys = [], set()
        # 先放「該頁圖片」（若有）
        for it in page_images:
            pay = it.get("payload") or {}
            dk = _dedup_key_from_payload(pay)
            if dk in seen_img_keys:
                continue
            pair = _safe_full_image(pay)
            if not pair:
                continue
            seen_img_keys.add(dk)
            image_cards.append(pair)

        # 再補其他 image payload
        try:
            for p in points:
                pay = p.get("payload") if "payload" in p else p
                if (pay.get("type") or "").lower() == "image":
                    dk = _dedup_key_from_payload(pay)
                    if dk in seen_img_keys:
                        continue
                    pair = _safe_full_image(pay)
                    if not pair:
                        continue
                    seen_img_keys.add(dk)
                    image_cards.append(pair)
        except Exception as e:
            log.warning(f"補圖檢索失敗（datasheet）：{e}")

        # 使用者上傳圖（若存在）
        if image_path and os.path.exists(image_path):
            head = os.path.basename(image_path)
            image_cards.insert(0, (image_path, head))
            seen_img_keys.add(os.path.basename(image_path))

        if wf_payload:
            for s in _workflow_steps(wf_payload):
                pd_text = _step_caption_text(s)
                idx = s.get("index")
                step_prefix = f"[步驟 {idx if idx is not None else ''}] "
                for rel in _step_images(s):
                    img_abs = rel if os.path.isabs(rel) else os.path.join(app.LDI_workflow_folder, rel)
                    if not os.path.exists(img_abs):
                        continue
                    dk = os.path.relpath(img_abs, start=app.LDI_workflow_folder) if img_abs.startswith(app.LDI_workflow_folder) else os.path.basename(img_abs)
                    if dk in seen_img_keys:
                        continue
                    seen_img_keys.add(dk)
                    cap = (step_prefix + (pd_text or os.path.basename(rel))).strip()
                    image_cards.append((img_abs, cap))

        # ============= (4) context 片段（混合：文字 + workflow + 圖片 caption） =============
        top_k, ctx_snips = 6, []
        text_snips, wf_snips, cap_snips = [], [], []

        def _pick_text_any(p):
            if isinstance(p, dict) and isinstance(p.get("snippet"), str) and p["snippet"].strip():
                return p["snippet"].strip()
            pay = p.get("payload") if "payload" in p else p
            for k in ("content", "text", "summary", "desc", "caption", "title"):
                v = pay.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
            return None

        res_items = []
        seen_src = set()

        points_sorted = sorted(points, key=lambda x: float(x.get("score", 0.0)), reverse=True)
        for p in points_sorted:
            pay = p.get("payload") if "payload" in p else p
            if (pay.get("type") or "").lower() in ("image", "workflows", "workflow", "workflow_steps"):
                continue
            t = _pick_text_any(p)
            if not t:
                continue
            tag = _src(pay)
            key = (pay.get("pdf_name"), pay.get("page_name"))
            if key in seen_src:
                continue
            seen_src.add(key)
            text_snips.append(f"{t}\n{tag}".strip())
            res_items.append({
                "title": pay.get("title") or pay.get("doc") or "",
                "snippet": t,
                "source": tag.strip("（）()") or ""
            })
            if len(text_snips) >= 12:
                break

        # 強制保留「指定頁」的一段文字
        if manual_page_hits:
            pay0 = manual_page_hits[0].get("payload") or {}
            key0 = (pay0.get("pdf_name"), pay0.get("page_name"))
            if key0 not in seen_src:
                forced_snip = None
                for k in ("content", "text", "caption", "title"):
                    v = pay0.get(k)
                    if isinstance(v, str) and v.strip():
                        forced_snip = v.strip()
                        break
                if forced_snip:
                    tag0 = _src(pay0)
                    text_snips = [f"{forced_snip}\n{tag0}"] + text_snips
                    res_items.insert(0, {
                        "title": pay0.get("title") or pay0.get("doc") or "",
                        "snippet": forced_snip,
                        "source": tag0.strip("（）()") or ""
                    })

        # workflow 片段
        if wf_payload:
            wf_chunks = []
            for s in _workflow_steps(wf_payload)[:8]:
                content = (s.get("content") or "").strip()
                if content:
                    wf_chunks.append(content)
                    res_items.append({
                        "title": _workflow_name(wf_payload),
                        "snippet": content,
                        "source": "workflow 步驟"
                    })
            wf_snips.extend(wf_chunks)

        # 圖片 caption
        for img_path, cap in image_cards[:6]:
            cap = (cap or "").strip()
            if not cap:
                cap = os.path.basename(img_path)
            cap_snips.append(cap)
            if len(cap_snips) <= 5:
                res_items.append({
                    "title": "圖片說明",
                    "snippet": cap,
                    "source": os.path.basename(img_path)
                })

        def _avg_score_for(bucket_points: list[dict]) -> float:
            if not bucket_points:
                return 0.0
            return float(sum(float(p.get("score", 0.0)) for p in bucket_points) / max(1, len(bucket_points)))

        avg_text = _avg_score_for(points_sorted) if text_snips else 0.0
        avg_wf   = 1.0 if wf_snips else 0.0
        avg_cap  = 0.6 if cap_snips else 0.0

        w_text = (0.60 * (1.0 + min(len(text_snips), 10)/10.0)) * (0.5 + avg_text)
        w_cap  = (0.25 * (1.0 + min(len(cap_snips), 6)/6.0))   * (0.5 + avg_cap)
        w_wf   = (0.15 * (1.0 + min(len(wf_snips), 4)/4.0))    * (0.5 + avg_wf)

        if (w_text + w_cap + w_wf) == 0:
            alloc = {"text": 0, "cap": 0, "wf": 0}
        else:
            total_slots = top_k
            alloc = {
                "text": int(round(total_slots * w_text / (w_text + w_cap + w_wf))),
                "cap":  int(round(total_slots * w_cap  / (w_text + w_cap + w_wf))),
                "wf":   int(round(total_slots * w_wf   / (w_text + w_cap + w_wf))),
            }
            diff = total_slots - sum(alloc.values())
            if diff != 0:
                top_key = max(("text","cap","wf"), key=lambda k: alloc[k])
                alloc[top_key] += diff
            if wf_snips and alloc["wf"] == 0:
                if alloc["text"] > 0:
                    alloc["text"] -= 1
                elif alloc["cap"] > 0:
                    alloc["cap"] -= 1
                alloc["wf"] = 1
            if manual_page_hits and alloc["text"] == 0:
                if alloc["cap"] > 0: alloc["cap"] -= 1
                elif alloc["wf"] > 0: alloc["wf"] -= 1
                alloc["text"] = 1

        ctx_snips += text_snips[:alloc.get("text", 0)]
        ctx_snips += cap_snips[:alloc.get("cap", 0)]
        ctx_snips += wf_snips[:alloc.get("wf", 0)]
        if len(ctx_snips) < top_k:
            ctx_snips += text_snips[alloc.get("text", 0):top_k]
        if len(ctx_snips) < top_k:
            ctx_snips += cap_snips[alloc.get("cap", 0):top_k]
        if len(ctx_snips) < top_k:
            ctx_snips += wf_snips[alloc.get("wf", 0):top_k]

        # ===== 命中該頁但沒有文字 → 直接保底回答並顯示圖片 =====
        if manual_page_hits and not ctx_snips:
            pay0 = manual_page_hits[0]["payload"]
            msg = f"已找到《{pay0.get('pdf_name','')}》{pay0.get('page_name','')}。此頁主要為圖片或無可擷取文字內容；請查看左側圖片區。"
            history = history + [{"role": "assistant", "content": msg}]

            if image_cards:
                img_state = {"items": image_cards, "idx": 0}
                img1, cap1, prev1, next1, page1, img_state_norm = _render_img_view(img_state)
            else:
                img1 = gr.update(value=None, visible=False)
                cap1 = gr.update(value="", visible=False)
                prev1 = gr.update(visible=False)
                next1 = gr.update(visible=False)
                page1 = gr.update(value="", visible=False)
                img_state_norm = {"items": [], "idx": 0}

            elapsed = time.time() - start
            yield (
                history, "",
                img1, cap1, prev1, next1, page1, img_state_norm,
                gr.update(value=f" Answered in {elapsed:.1f}s", visible=True),
                gr.update(value="", visible=False), gr.update(value="", visible=False),
                gr.update(visible=False), gr.update(visible=False), {"items": [], "idx": 0},
                {"payload": None, "visible": 0}, gr.update(visible=False),
            )
            return

        # 無任何片段且無 workflow/圖片 → 提示無命中
        if not ctx_snips and not wf_payload and not image_cards:
            elapsed = time.time() - start
            a = "（知識庫沒有命中，請嘗試改寫關鍵字、縮小範圍，或指定 PDF 檔名與頁碼）"
            history = history + [{"role": "assistant", "content": a}]
            yield (
                history, "",
                gr.update(value=None, visible=False),
                gr.update(value="", visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(value="", visible=False),
                {"items": [], "idx": 0},
                gr.update(value=f"❌ No hits in {elapsed:.1f}s", visible=True),
                gr.update(value="", visible=False),
                gr.update(value="", visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                {"items": [], "idx": 0},
                {"payload": None, "visible": 0},
                gr.update(visible=False),
            )
            return

        # ============= (5) LLM 串流（保留原樣） =============
        joined = "\n\n---\n\n".join(ctx_snips)[:4000]
        context_block = (
            "你將根據以下知識庫片段回答問題；若片段不足，請明確說明不足，不要自行捏造。\n"
            "回答時盡量引用片段中的關鍵詞，並保持口吻自然、人性化。\n\n"
            f"【知識庫片段】\n{joined}\n"
        )
        past_history = [{"role": "system", "content": context_block}] + (history[:-1])
        history = history + [{"role": "assistant", "content": ""}]

        partial, last_tick = "", None
        try:
            for partial in app.gpt.response_stream(user_message or q_img or "", past_history):
                history[-1]["content"] = partial
                tick = round(time.time() - start, 1)
                status = gr.update(value=f" Thinking… {tick:.1f}s", visible=True) if tick != last_tick else gr.update()
                last_tick = tick
                yield (
                    history, "",
                    gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                    status,
                    gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),  # 檢索分頁暫不變
                    gr.update(), gr.update(),  # workflow 暫不變
                )
        except Exception as e:
            log.warning(f"bot_reply: stream failed: {e}")
            history[-1]["content"] = f"（模型串流失敗：{e}）"
        if not (history[-1].get("content") or "").strip():
            history[-1]["content"] = "（本次未產生可顯示的文字回覆）"

        # ============= (6) 串流完成：左欄圖片 / 右欄 workflow 與檢索結果分頁 =============
        if image_cards:
            img_state = {"items": image_cards, "idx": 0}
            img1, cap1, prev1, next1, page1, img_state_norm = _render_img_view(img_state)
            history[-1]["content"] = (history[-1]["content"] + "\n\n（見左側圖片）").strip()
        else:
            img1 = gr.update(value=None, visible=False)
            cap1 = gr.update(value="", visible=False)
            prev1 = gr.update(visible=False)
            next1 = gr.update(visible=False)
            page1 = gr.update(value="", visible=False)
            img_state_norm = {"items": [], "idx": 0}

        if res_items:
            res_state_norm = {"items": res_items, "idx": 0}
            res_title_u, res_body_u, res_prev_u, res_next_u, res_state_u = _render_res_page(res_state_norm)
        else:
            res_title_u = gr.update(value="", visible=False)
            res_body_u  = gr.update(value="", visible=False)
            res_prev_u  = gr.update(visible=False)
            res_next_u  = gr.update(visible=False)
            res_state_u = {"items": [], "idx": 0}

        wf_state = {"payload": None, "visible": 0}
        next_btn_upd = gr.update(visible=False)
        if wf_payload:
            first_chunk_msg = _render_steps_as_message(wf_payload, 0, 3)
            history = history + [{"role": "assistant", "content": first_chunk_msg}]
            wf_state = {"payload": wf_payload, "visible": 3}
            has_more = 3 < len(_workflow_steps(wf_payload))
            next_btn_upd = gr.update(visible=has_more)

        elapsed = time.time() - start
        yield (
            history, "",
            img1, cap1, prev1, next1, page1, img_state_norm,
            gr.update(value=f" Answered in {elapsed:.1f}s", visible=True),
            res_title_u, res_body_u, res_prev_u, res_next_u, res_state_u,
            wf_state, next_btn_upd,
        )
        return

















        # def bot_reply(user_message, image_path, history):
        #     start = time.time()
        #     # 把「你貼了圖」記錄到 history（文字訊息仍以 user_message 為主）
        #     user_note = user_message or ""
        #     if image_path:
        #         user_note = (user_note + ("\n（已附圖）" if user_note else "（已附圖）")).strip()
        #     history = (history or []) + [{"role": "user", "content": user_note}]
        #     # 初始 UI 清空/待命
        #     yield (
        #         history, "",
        #         # 左：圖片分頁
        #         gr.update(value=None, visible=False),  # img
        #         gr.update(value="", visible=False),    # caption
        #         gr.update(visible=False),              # prev
        #         gr.update(visible=False),              # next
        #         gr.update(value="", visible=False),    # page
        #         {"items": [], "idx": 0},               # img_state
        #         # 右：狀態列 + 檢索結果分頁 + workflow
        #         gr.update(value="🔎 Searching knowledge base…", visible=True),
        #         # 檢索結果分頁先隱藏
        #         gr.update(value="", visible=False),    # res_title
        #         gr.update(value="", visible=False),    # res_body
        #         gr.update(visible=False),              # res_prev
        #         gr.update(visible=False),              # res_next
        #         {"items": [], "idx": 0},               # res_state
        #         # workflow
        #         {"payload": None, "visible": 0},       # wf_state
        #         gr.update(visible=False),              # wf_next_btn
        #     )

        #     # ① 檢索：文字 +（可選）圖片轉文字
        #     try:
        #         points = _flatten_points(app.Q_AI_search.retrival(user_message or "") or [])
        #     except Exception as e:
        #         log.warning(f"bot_reply: Qdrant 檢索失敗：{e}")
        #         points = []

        #     q_img = None
        #     if image_path:
        #         try:
        #             raw = app.agent_tools["image_to_text"].invoke({"image_path": image_path, "pdf_base": "不指定", "top_k": 5}) or {}
        #             q_img = (raw.get("query") or "").strip() or None
        #         except Exception as e:
        #             log.warning(f"image_to_text 失敗：{e}")
        #             q_img = None

        #     if q_img:
        #         try:
        #             img_points = _flatten_points(app.Q_AI_search.retrival(q_img) or [])
        #             points = (points or []) + img_points
        #         except Exception as e:
        #             log.warning(f"bot_reply: 以圖查詢詞檢索失敗：{e}")

        #     # ② workflow 命中（一般 → workflows-only → 名稱強比對）
        #     def _pick_workflow(ps):
        #         for p in ps:
        #             if _is_workflow_point(p) and _workflow_steps(p):
        #                 return p
        #         return None

        #     wf_payload = _pick_workflow(points)
        #     if not wf_payload:
        #         try:
        #             wf_only = _flatten_points(app.Q_AI_search.retrival(user_message or q_img or "", filters={"type": "workflows"}) or [])
        #         except Exception as e:
        #             log.warning(f"workflow-only 檢索失敗：{e}")
        #             wf_only = []
        #         wf_payload = _pick_workflow(wf_only)
        #         if wf_only:
        #             points = (points or []) + wf_only

        #     if not wf_payload:
        #         q_norm = ((user_message or q_img or "")).strip().lower()
        #         for p in points:
        #             name = (_workflow_name(p) or "").lower()
        #             wid = str(p.get("workflow_id") or "").lower()
        #             if (name and name in q_norm) or (wid and wid in q_norm) or (q_norm and q_norm == name):
        #                 if _workflow_steps(p):
        #                     wf_payload = p
        #                     break

        #     # ③ 左欄圖片清單（datasheet 圖 + workflow 圖 + 使用者上傳圖）
        #     def _dedup_key_from_payload(p):
        #         rel = (p.get("path") or "").replace("\\", "/")
        #         return rel.split("img/", 1)[-1] if "img/" in rel else os.path.basename(rel or "")

        #     image_cards, seen_keys = [], set()
        #     try:
        #         for p in points:
        #             if (p.get("type") or "").lower() == "image":
        #                 full = _resolve_image_fullpath(p)
        #                 if not full:
        #                     continue
        #                 dk = _dedup_key_from_payload(p)
        #                 if dk in seen_keys:
        #                     continue
        #                 seen_keys.add(dk)
        #                 caption = _format_image_caption(p)
        #                 image_cards.append((full, caption))
        #     except Exception as e:
        #         log.warning(f"補圖檢索失敗（datasheet）：{e}")

        #     # 把使用者上傳的圖片插到第一張（若存在）
        #     if image_path and os.path.exists(image_path):
        #         head = os.path.basename(image_path)
        #         image_cards.insert(0, (image_path, head))
        #         seen_keys.add(os.path.basename(image_path))

        #     if wf_payload:
        #         for s in _workflow_steps(wf_payload):
        #             pd_text = _step_caption_text(s)
        #             idx = s.get("index")
        #             step_prefix = f"[步驟 {idx if idx is not None else ''}] "
        #             for rel in _step_images(s):
        #                 img_abs = rel if os.path.isabs(rel) else os.path.join(app.LDI_workflow_folder, rel)
        #                 if not os.path.exists(img_abs):
        #                     continue
        #                 dk = os.path.relpath(img_abs, start=app.LDI_workflow_folder) if img_abs.startswith(app.LDI_workflow_folder) else os.path.basename(img_abs)
        #                 if dk in seen_keys:
        #                     continue
        #                 seen_keys.add(dk)
        #                 cap = (step_prefix + (pd_text or os.path.basename(rel))).strip()
        #                 image_cards.append((img_abs, cap))

        #     # ④ context 片段（混合：文字 + workflow + 圖片 caption）
        #     top_k, ctx_snips = 6, []
        #     text_snips, wf_snips, cap_snips = [], [], []

        #     def _pick_text(p):
        #         for k in ("text", "content", "summary", "desc", "caption","title"):
        #             v = p.get(k)
        #             if isinstance(v, str) and v.strip():
        #                 return v.strip()
        #         return None

        #     def _src(p):
        #         pdf = p.get("pdf_name") or p.get("pdf") or ""
        #         page = p.get("page_name") or p.get("page") or ""
        #         return f"（{pdf} {page}）".strip() if (pdf or page) else ""

        #     res_items = []

        #     # 文字片段
        #     for p in points:
        #         if (p.get("type") or "").lower() in ("image", "workflows", "workflow", "workflow_steps"):
        #             continue
        #         t = _pick_text(p)
        #         if t:
        #             tag = _src(p)
        #             text_snips.append(f"{t}\n{tag}".strip())
        #             res_items.append({
        #                 "title": p.get("title") or p.get("doc") or "",
        #                 "snippet": t,
        #                 "source": tag.strip("（）()") or ""
        #             })

        #     # workflow 片段
        #     if wf_payload and not text_snips:
        #         for s in _workflow_steps(wf_payload)[:8]:
        #             content = (s.get("content") or "").strip()
        #             if content:
        #                 wf_snips.append(content)
        #                 res_items.append({
        #                     "title": _workflow_name(wf_payload),
        #                     "snippet": content,
        #                     "source": "workflow 步驟"
        #                 })

        #     # 圖片 caption（含上傳圖）
        #     for img_path, cap in image_cards[:6]:
        #         cap = (cap or "").strip()
        #         if not cap:
        #             cap = _content_via_lookup(img_path, pdf_base=None) or os.path.basename(img_path)
        #         cap_snips.append(cap)
        #         if len(cap_snips) <= 5:
        #             res_items.append({
        #                 "title": "圖片說明",
        #                 "snippet": cap,
        #                 "source": os.path.basename(img_path)
        #             })

        #     # 混合配比
        #     MIX = {"text": 3, "cap": 2, "wf": 2}
        #     ctx_snips += text_snips[:MIX["text"]]
        #     ctx_snips += cap_snips[:MIX["cap"]]
        #     ctx_snips += wf_snips[:MIX["wf"]]
        #     if len(ctx_snips) < top_k:
        #         ctx_snips += text_snips[MIX["text"]:top_k]
        #     if len(ctx_snips) < top_k:
        #         ctx_snips += cap_snips[MIX["cap"]:top_k]
        #     if len(ctx_snips) < top_k:
        #         ctx_snips += wf_snips[MIX["wf"]:top_k]

        #     if not ctx_snips and not wf_payload and not image_cards:
        #         elapsed = time.time() - start
        #         a = "（知識庫沒有命中，請嘗試改寫關鍵字、縮小範圍，或指定 PDF 檔名）"
        #         history = history + [{"role": "assistant", "content": a}]
        #         yield (
        #             history, "",
        #             # 左
        #             gr.update(value=None, visible=False),
        #             gr.update(value="", visible=False),
        #             gr.update(visible=False),
        #             gr.update(visible=False),
        #             gr.update(value="", visible=False),
        #             {"items": [], "idx": 0},
        #             # 右 狀態 + 檢索分頁 + workflow
        #             gr.update(value=f"❌ No hits in {elapsed:.1f}s", visible=True),
        #             gr.update(value="", visible=False),
        #             gr.update(value="", visible=False),
        #             gr.update(visible=False),
        #             gr.update(visible=False),
        #             {"items": [], "idx": 0},
        #             {"payload": None, "visible": 0},
        #             gr.update(visible=False),
        #         )
        #         return

        #     # ⑤ LLM 串流（只更新聊天文字）
        #     joined = "\n\n---\n\n".join(ctx_snips)[:4000]
        #     context_block = (
        #         "你將根據以下知識庫片段回答問題；若片段不足，請明確說明不足，不要自行捏造。\n"
        #         "回答時盡量引用片段中的關鍵詞，並保持口吻自然、人性化。\n\n"
        #         f"【知識庫片段】\n{joined}\n"
        #     )
        #     past_history = [{"role": "system", "content": context_block}] + (history[:-1])
        #     history = history + [{"role": "assistant", "content": ""}]

        #     partial, last_tick = "", None
        #     try:
        #         for partial in app.gpt.response_stream(user_message or q_img or "", past_history):
        #             history[-1]["content"] = partial
        #             tick = round(time.time() - start, 1)
        #             status = gr.update(value=f" Thinking… {tick:.1f}s", visible=True) if tick != last_tick else gr.update()
        #             last_tick = tick
        #             yield (
        #                 history, "",
        #                 gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        #                 status,
        #                 gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),  # 檢索分頁暫不變
        #                 gr.update(), gr.update(),  # workflow 暫不變
        #             )
        #     except Exception as e:
        #         log.warning(f"bot_reply: stream failed: {e}")
        #         history[-1]["content"] = f"（模型串流失敗：{e}）"
        #     if not (history[-1].get("content") or "").strip():
        #         history[-1]["content"] = "（本次未產生可顯示的文字回覆）"

        #     # ⑥ 串流完成 → 左欄載入圖片分頁；右欄如命中 workflow 加入前 3 步訊息；右欄載入「檢索結果分頁」
        #     # 左欄
        #     if image_cards:
        #         img_state = {"items": image_cards, "idx": 0}
        #         img1, cap1, prev1, next1, page1, img_state_norm = _render_img_view(img_state)
        #         history[-1]["content"] = (history[-1]["content"] + "\n\n（見左側圖片）").strip()
        #     else:
        #         img1 = gr.update(value=None, visible=False)
        #         cap1 = gr.update(value="", visible=False)
        #         prev1 = gr.update(visible=False)
        #         next1 = gr.update(visible=False)
        #         page1 = gr.update(value="", visible=False)
        #         img_state_norm = {"items": [], "idx": 0}

        #     # 檢索結果分頁（右欄）
        #     if res_items:
        #         res_state_norm = {"items": res_items, "idx": 0}
        #         res_title_u, res_body_u, res_prev_u, res_next_u, res_state_u = _render_res_page(res_state_norm)
        #     else:
        #         res_title_u = gr.update(value="", visible=False)
        #         res_body_u  = gr.update(value="", visible=False)
        #         res_prev_u  = gr.update(visible=False)
        #         res_next_u  = gr.update(visible=False)
        #         res_state_u = {"items": [], "idx": 0}

        #     # workflow
        #     wf_state = {"payload": None, "visible": 0}
        #     next_btn_upd = gr.update(visible=False)
        #     if wf_payload:
        #         first_chunk_msg = _render_steps_as_message(wf_payload, 0, 3)
        #         history = history + [{"role": "assistant", "content": first_chunk_msg}]
        #         wf_state = {"payload": wf_payload, "visible": 3}
        #         has_more = 3 < len(_workflow_steps(wf_payload))
        #         next_btn_upd = gr.update(visible=has_more)

        #     elapsed = time.time() - start
        #     yield (
        #         history, "",
        #         img1, cap1, prev1, next1, page1, img_state_norm,
        #         gr.update(value=f" Answered in {elapsed:.1f}s", visible=True),
        #         res_title_u, res_body_u, res_prev_u, res_next_u, res_state_u,
        #         wf_state, next_btn_upd,
        #     )
        #     return

    # 綁定 Tab2 送出（加入圖片輸入）
    with demo:
        tab2_chatbox.submit(
            fn=bot_reply,
            inputs=[tab2_chatbox, tab2_input_image, tab2_chatbot],  # 夾帶 tab2_input_image
            outputs=[
                tab2_chatbot, tab2_chatbox,
                # 左欄圖片分頁
                tab2_img, tab2_img_caption, tab2_prev_btn, tab2_next_btn, tab2_page_info, tab2_img_state,
                # 右欄狀態 + 檢索結果分頁 + workflow
                tab2_status,
                tab2_res_title, tab2_res_body, tab2_res_prev, tab2_res_next, tab2_res_state,
                tab2_wf_state, tab2_wf_next_btn,
            ],
        )

        # 模型切換
        def on_switch_model(model_name: str):
            try:
                app.apply_llm_profile(model_name)
            except Exception as e:
                log.warning(f"切換模型失敗：{e}")
            return gr.update(label=getattr(app, "active_llm_profile", model_name)), \
                    gr.update(value=f"** 目前模型：{getattr(app, 'active_llm_profile', model_name)}**")

        model_dd.change(fn=on_switch_model, inputs=[model_dd], outputs=[tab2_chatbot, model_badge], queue=False)

        # 資料集切換
        def on_switch_dataset(ds_name: str):
            app.apply_dataset(ds_name)
            return {
                # Tab1
                tab1_pdf_dropdown: gr.update(choices=app.pdf_list, value="不指定"),
                tab1_mode_dd: gr.update(value="混合（文+圖）"),
                tab1_input_text: "",
                tab1_input_image: None,
                tab1_result_markdown: app.welcome_msg["tab1_result_markdown"],
                tab1_result_img: None,
                tab1_result_img_captions: "",
                qa_history_state: [],
                qa_chat: [],
                # Tab2 左圖片分頁 + 輸入
                tab2_chatbot: gr.update(value=[], label=getattr(app, "active_llm_profile", "Chatbot")),
                tab2_chatbox: "",
                tab2_input_image: None,
                tab2_img: gr.update(value=None, visible=False),
                tab2_img_caption: gr.update(value="", visible=False),
                tab2_prev_btn: gr.update(visible=False),
                tab2_next_btn: gr.update(visible=False),
                tab2_page_info: gr.update(value="", visible=False),
                tab2_img_state: {"items": [], "idx": 0},
                # 右：狀態 + 檢索分頁 + workflow
                model_badge: gr.update(value=f"**🧠 目前模型：{getattr(app, 'active_llm_profile', 'Chatbot')}**"),
                tab2_status: gr.update(value="", visible=False),
                tab2_res_title: gr.update(value="", visible=False),
                tab2_res_body: gr.update(value="", visible=False),
                tab2_res_prev: gr.update(visible=False),
                tab2_res_next: gr.update(visible=False),
                tab2_res_state: {"items": [], "idx": 0},
                tab2_wf_state: {"payload": None, "visible": 0},
                tab2_wf_next_btn: gr.update(visible=False),
            }

        dataset_dd.change(
            fn=on_switch_dataset, inputs=[dataset_dd],
            outputs=[
                tab1_pdf_dropdown, tab1_mode_dd, tab1_input_text, tab1_input_image, tab1_result_markdown,
                tab1_result_img, tab1_result_img_captions, qa_history_state, qa_chat,
                tab2_chatbot, tab2_chatbox, tab2_input_image, tab2_img, tab2_img_caption, tab2_prev_btn, tab2_next_btn, tab2_page_info,
                tab2_img_state, model_badge, tab2_status,
                tab2_res_title, tab2_res_body, tab2_res_prev, tab2_res_next, tab2_res_state,
                tab2_wf_state, tab2_wf_next_btn
            ],
        )

        # Reset All
        def reset_all():
            return {
                # Tab1
                tab1_input_text: gr.update(value=None),
                tab1_input_image: gr.update(value=None),
                tab1_mode_dd: gr.update(value="混合（文+圖）"),
                tab1_result_img: gr.update(value=None),
                tab1_result_img_captions: gr.update(value=""),
                tab1_result_markdown: gr.update(value=app.welcome_msg["tab1_result_markdown"]),
                tab1_pdf_dropdown: gr.update(value="不指定"),
                qa_history_state: [],
                qa_chat: [],
                # Tab2 左圖片分頁 + 輸入
                tab2_chatbot: gr.update(value=[], label=getattr(app, "active_llm_profile", "Chatbot")),
                tab2_chatbox: gr.update(value=""),
                tab2_input_image: gr.update(value=None),
                tab2_img: gr.update(value=None, visible=False),
                tab2_img_caption: gr.update(value="", visible=False),
                tab2_prev_btn: gr.update(visible=False),
                tab2_next_btn: gr.update(visible=False),
                tab2_page_info: gr.update(value="", visible=False),
                tab2_img_state: {"items": [], "idx": 0},
                # 右：狀態 + 檢索分頁 + workflow
                model_badge: gr.update(value=f"**🧠 目前模型：{getattr(app, 'active_llm_profile', 'Chatbot')}**"),
                tab2_status: gr.update(value="", visible=False),
                tab2_res_title: gr.update(value="", visible=False),
                tab2_res_body: gr.update(value="", visible=False),
                tab2_res_prev: gr.update(visible=False),
                tab2_res_next: gr.update(visible=False),
                tab2_res_state: {"items": [], "idx": 0},
                tab2_wf_state: {"payload": None, "visible": 0},
                tab2_wf_next_btn: gr.update(visible=False),
            }

        reset_button.click(
            fn=reset_all,
            outputs=[
                tab1_input_text, tab1_input_image, tab1_mode_dd, tab1_result_img, tab1_result_img_captions,
                tab1_result_markdown, tab1_pdf_dropdown, qa_history_state, qa_chat,
                tab2_chatbot, tab2_chatbox, tab2_input_image, tab2_img, tab2_img_caption, tab2_prev_btn, tab2_next_btn, tab2_page_info,
                tab2_img_state, model_badge, tab2_status,
                tab2_res_title, tab2_res_body, tab2_res_prev, tab2_res_next, tab2_res_state,
                tab2_wf_state, tab2_wf_next_btn
            ],
        )

    demo.queue()
    return demo
