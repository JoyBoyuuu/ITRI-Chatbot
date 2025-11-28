# app/utils/qdrant_tools.py
from __future__ import annotations
from typing import Any, Dict, List, Tuple, Optional, Callable
import os
import re
import itertools

from langchain_core.tools import tool
from app.utils.qdrant import Qdrant_AI_Search
from app.utils.gpt_model import GPT41_model
from qdrant_client.http import models as qmodels  # for scroll

print("[TOOLS] qdrant_tools loaded from:", __file__, flush=True)

# --- 圖→文字 Adapter：把 GPT41_model 變成 caption_fn(image_path)->str ---
def make_gpt_caption_fn(gpt: GPT41_model):
    def _fn(image_path: str) -> str:
        data = gpt.caption_compact(image_path)
        cap = (data.get("caption") or "").strip()
        kws = [k.strip() for k in (data.get("keywords") or []) if k and isinstance(k, str)]
        if kws:
            return f"{cap}. Keywords: {', '.join(kws)}"
        return cap
    return _fn

# --- 正確載入 build_query_from_image ---
try:
    from app.utils.caption_ocr import build_query_from_image
except Exception:
    def build_query_from_image(image_path: str, caption_fn: Callable[[str], str], ocr_fn: Callable[[str], str]):
        cap = (caption_fn(image_path) or "").strip()
        ocr = (ocr_fn(image_path) or "").strip()
        query = " ".join([p for p in (cap, ocr) if p])[:512]
        dbg = {"caption": cap, "ocr": ocr, "used_query": query, "image_path": image_path, "fallback": True}
        return query, dbg

# ---------------- 共用小工具 ----------------
def _pdf_base(name: str) -> str:
    if not name:
        return ""
    m = re.search(r'_(\d{6})_(\d{6})$', name)
    return name[:m.start()] if m else name

def _ptype_of(payload: Dict[str, Any]) -> str:
    return str((payload or {}).get("type") or "").strip().lower()

def _resolve_image_fullpath(image_root: str, payload: Dict[str, Any]) -> Optional[str]:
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
    candidates.append(_pdf_base(folder))
    for cand in candidates:
        full = os.path.join(image_root, cand, rel)
        if os.path.exists(full):
            return full
    return None

def _normalize_hits(raw_hits):
    """把 retrival() 的各種回傳格式統一成 [{'id','score','payload','_ptype'}]."""
    if isinstance(raw_hits, dict):
        for k in ("points", "result", "hits", "data"):
            if isinstance(raw_hits.get(k), list):
                raw_hits = raw_hits[k]
                break
        else:
            raw_hits = []
    norm = []
    for it in (raw_hits or []):
        if not isinstance(it, dict):
            continue
        payload = it.get("payload") if isinstance(it.get("payload"), dict) else None
        if payload is None:
            payload = it  # 舊版：直接回 payload
        pid = it.get("id") or payload.get("id")
        score = it.get("score", 0.0)
        norm.append({
            "id": pid,
            "score": score,
            "payload": payload,
            "_ptype": str((payload.get("type") or "")).strip().lower(),
        })
    return norm

def _retrival_text(qa: Qdrant_AI_Search, query_text: str, *, filters: Dict[str, str], top_k: int):
    """僅用 text 向量空間查詢；不傳遞不存在的參數鍵。"""
    try:
        return qa.retrival(query_text, filters=filters, top_k=top_k, vector_name="text") or []
    except Exception:
        pass
    try:
        return qa.retrival(query_text, vector_name="text") or []
    except Exception:
        pass
    try:
        return qa.retrival(query_text) or []
    except Exception as e:
        print(f"[SRCH] retrival_text all variants failed: {e}", flush=True)
        return []

# ========= 動態解析 workflow 內的 PDF/頁碼引用，並抓對應圖片 =========
_PAGE_PATTERNS = [
    r'(?:p\.?\s*|page\s*)(\d+)(?:\s*[-~–—至]\s*(\d+))?',      # p.126 / p 126 / page 126-128
    r'第\s*(\d+)\s*頁(?:\s*[-~–—至]\s*第\s*(\d+)\s*頁)?',      # 第126頁 / 第126-128頁
    r'\b(\d+)\s*[-~–—]\s*(\d+)\b',                            # 126-128（純數字區間，保守用）
    r'\b(\d{1,4})\b',                                         # 126（單獨數字，弱訊號；需附近有 pdf 名稱）
]
_PAGE_RES = [re.compile(pat, re.IGNORECASE) for pat in _PAGE_PATTERNS]
_PDF_NAME_RE = re.compile(r'([\w\u4e00-\u9fff\-\s\(\)（）：:]+?)\.pdf', re.UNICODE | re.IGNORECASE)

def _expand_page_span(a: str, b: Optional[str]) -> List[int]:
    try:
        x = int(a)
        if b is None:
            return [x]
        y = int(b)
        lo, hi = sorted((x, y))
        return list(range(lo, hi + 1))[:50]
    except Exception:
        return []

def _parse_pdf_page_refs_dynamic(text: str) -> List[Tuple[Optional[str], List[int]]]:
    """
    從任意句子中抽出 [(pdf_base|None, [pages...]), ...]
    - pdf 名稱可缺省（None），之後會用跨 pdf 搜尋補齊
    - 支援 p.126 / page126 / 第126頁 / 區間 / 純數字（弱；需附近有 .pdf）
    """
    out: List[Tuple[Optional[str], List[int]]] = []
    s = text or ""
    for pat_idx, r in enumerate(_PAGE_RES):
        for m in r.finditer(s):
            start = m.start()
            # 往前 120 字尋找最近的 .pdf 名稱
            ctx = s[max(0, start - 120): start]
            pdf_base = None
            m_pdf_all = list(_PDF_NAME_RE.finditer(ctx))
            if m_pdf_all:
                pdf_full = m_pdf_all[-1].group(1).strip()
                if pdf_full:
                    pdf_base = pdf_full

            pages = _expand_page_span(m.group(1), (m.group(2) if m.lastindex and m.lastindex >= 2 else None))
            # 純數字模式（最後一個 pattern）若沒有 pdf 名稱就跳過，避免誤判一般數字
            if pat_idx == len(_PAGE_RES) - 1 and pdf_base is None:
                continue
            if pages:
                out.append((pdf_base, pages))

    # 合併相同 (pdf_base, page) 去重
    seen = set()
    merged: List[Tuple[Optional[str], List[int]]] = []
    for pdf_base, pages in out:
        for p in pages:
            key = (pdf_base, p)
            if key in seen:
                continue
            seen.add(key)
            merged.append((pdf_base, [p]))
    return merged

def _scroll_images_by_pdf_page(qa, pdf_base: Optional[str], page_num: int) -> List[Dict[str, Any]]:
    """
    回傳該 (pdf_base?, page_num) 的所有 image payload。
    - 若 pdf_base 為 None，改為「跨所有 pdf_base」搜尋該頁碼的常見 page_name 寫法。
    """
    page_candidates = [f"Page {page_num}", f"第{page_num}頁", str(page_num)]
    out: List[Dict[str, Any]] = []

    def _scroll_one(f: qmodels.Filter) -> List[Dict[str, Any]]:
        try:
            pts, _ = qa.Qdrant_client.scroll(
                collection_name=qa.COLLECTION_NAME,
                scroll_filter=f,
                with_payload=True,
                with_vectors=False,
                limit=512,
            )
        except Exception:
            return []
        return [p.payload for p in (pts or []) if getattr(p, "payload", None)]

    if pdf_base:
        for pn in page_candidates:
            flt = qmodels.Filter(must=[
                qmodels.FieldCondition(key="type", match=qmodels.MatchValue(value="image")),
                qmodels.FieldCondition(key="pdf_base", match=qmodels.MatchValue(value=pdf_base)),
                qmodels.FieldCondition(key="page_name", match=qmodels.MatchValue(value=pn)),
            ])
            out.extend(_scroll_one(flt))
            if out:
                break
        return out

    # pdf_base 不明 → 跨 pdf 搜：用 should 方案（對 page_name 做 OR）
    must = [qmodels.FieldCondition(key="type", match=qmodels.MatchValue(value="image"))]
    should = [qmodels.FieldCondition(key="page_name", match=qmodels.MatchValue(value=pn)) for pn in page_candidates]
    flt = qmodels.Filter(must=must, should=should)
    return _scroll_one(flt)

def _collect_reference_images_dynamic(qa, image_root: str, steps: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    refs: List[Tuple[Optional[str], List[int]]] = []
    for s in (steps or []):
        refs.extend(_parse_pdf_page_refs_dynamic(s.get("content") or ""))

    # 去重 (pdf_base, page)
    uniq_pairs = []
    seen = set()
    for pdf_base, pages in refs:
        for p in pages:
            key = (pdf_base or "", p)
            if key in seen: 
                continue
            seen.add(key)
            uniq_pairs.append((pdf_base, p))

    gallery: List[Tuple[str, str]] = []
    seen_img = set()
    for pdf_base, page_num in uniq_pairs:
        payloads = _scroll_images_by_pdf_page(qa, pdf_base, page_num)
        for p in payloads:
            full = _resolve_image_fullpath(image_root, p)
            if not full:
                continue
            dup_key = (full, p.get("path"))
            if dup_key in seen_img:
                continue
            pdfb = p.get("pdf_base") or _pdf_base(p.get("pdf_name","")) or (pdf_base or "")
            _, _, short = (p.get("path","")).partition("img/")
            caption = f"{pdfb} / Page {page_num} / {(short or os.path.basename(p.get('path','')))}"
            gallery.append((full, caption))
            seen_img.add(dup_key)
    return gallery

# ---------------- 主檢索 ----------------
def _service_search(
    qa: Qdrant_AI_Search,
    query_text: str,
    *,
    pdf_base_filter: Optional[str] = None,
    only_images: bool = False,
    top_k: int = 12,
    image_root: Optional[str] = None,     # ★ 新增：補圖需要 image_root
) -> List[Dict[str, Any]]:

    def _run(filters: Dict[str, str]) -> List[Dict[str, Any]]:
        call_filters = dict(filters)
        if only_images:
            call_filters["type"] = "image"

        print(f"[SRCH] q={query_text!r} filters={call_filters} top_k={top_k}", flush=True)

        # 文字查詢一律走 text 空間；圖向量在 image_to_image()
        if isinstance(query_text, str) and query_text.strip():
            raw = _retrival_text(qa, query_text, filters=call_filters, top_k=top_k)
        else:
            try:
                raw = qa.retrival(query_text, filters=call_filters, top_k=top_k) or []
            except Exception as e:
                print(f"[SRCH] retrival(raw) failed: {e}", flush=True)
                raw = []

        hits = _normalize_hits(raw)
        print(f"[SRCH] got {len(hits)} raw hits before client-side filtering", flush=True)

        def _client_keep_images(hs):
            return [h for h in hs if (h.get("_ptype") == "image")]

        if only_images:
            hits = _client_keep_images(hits)
            if not hits and "type" in call_filters:
                try:
                    cf2 = dict(call_filters); cf2.pop("type", None)
                    print("[SRCH] retry without server-side type filter", flush=True)
                    if isinstance(query_text, str) and query_text.strip():
                        raw2 = _retrival_text(qa, query_text, filters=cf2, top_k=top_k)
                    else:
                        raw2 = qa.retrival(query_text, filters=cf2, top_k=top_k) or []
                    hits = _client_keep_images(_normalize_hits(raw2))
                except Exception:
                    pass
        else:
            # 只保留非 image（文字/頁面/工作流/步驟）
            hits = [h for h in hits if h.get("_ptype") != "image"]

            # === ★★ 工作流整併：把 workflow_steps 聚合成完整 workflows ★★
            wids = []
            for h in hits:
                p = (h.get("payload") or {})
                t = (p.get("type") or "").lower()
                wid = p.get("workflow_id")
                if t in ("workflows", "workflow_steps") and wid:
                    wids.append(wid)
            wids = list(dict.fromkeys(wids))

            if wids:
                aggregated = []
                # 先保留非工作流類型
                others = [h for h in hits if (h.get("_ptype") not in ("workflows", "workflow_steps"))]

                # 對每個 wid 到 Qdrant 拉回完整 workflow（用 scroll）
                for wid in wids:
                    try:
                        pts, _ = qa.Qdrant_client.scroll(
                            collection_name=qa.COLLECTION_NAME,
                            scroll_filter=qmodels.Filter(
                                must=[
                                    qmodels.FieldCondition(key="type", match=qmodels.MatchValue(value="workflows")),
                                    qmodels.FieldCondition(key="workflow_id", match=qmodels.MatchValue(value=wid)),
                                ]
                            ),
                            with_payload=True,
                            with_vectors=False,
                            limit=1,
                        )
                    except Exception as e:
                        print(f"[SRCH] scroll workflow {wid} failed: {e}", flush=True)
                        pts = []

                    if pts:
                        payload = pts[0].payload or {}
                        steps = payload.get("steps") or []
                        steps_sorted = sorted(
                            [s for s in steps if isinstance(s, dict)],
                            key=lambda s: (s.get("index") is None, s.get("index") or 0)
                        )
                        payload["steps"] = steps_sorted

                        # ★ 動態補圖：從 step 文字裡解析 PDF/頁碼引用 → 轉圖片路徑
                        if image_root:
                            try:
                                payload["ref_images"] = _collect_reference_images_dynamic(qa, image_root, steps_sorted)
                            except Exception:
                                payload["ref_images"] = []

                        aggregated.append({
                            "id": payload.get("workflow_id"),
                            "score": None,
                            "payload": payload,
                            "_ptype": "workflows",
                        })
                    else:
                        # 找不到主 workflow，就把命中的 steps 聚合（取 hits 中該 wid 的所有 step，排序後合成一筆）
                        steps_collected = []
                        title_guess = ""
                        pdf_guess = ""
                        tags_guess = []
                        for h in hits:
                            p = h.get("payload") or {}
                            if p.get("workflow_id") != wid:
                                continue
                            if not title_guess:
                                title_guess = (p.get("title") or p.get("doc_name") or p.get("pdf_name") or "")
                            if not pdf_guess:
                                pdf_guess = p.get("pdf_name") or p.get("doc_name") or ""
                            if not tags_guess:
                                tags_guess = [t for t in (p.get("tags") or []) if isinstance(t, str)]
                            if (p.get("type") or "") == "workflow_steps":
                                steps_collected.append({"index": p.get("step_index"), "content": p.get("content")})
                        steps_sorted = sorted(
                            [s for s in steps_collected if isinstance(s, dict)],
                            key=lambda s: (s.get("index") is None, s.get("index") or 0)
                        )
                        payload = {
                            "type": "workflows",
                            "workflow_id": wid,
                            "title": title_guess,
                            "pdf_name": pdf_guess,
                            "tags": tags_guess,
                            "steps": steps_sorted,
                            "remarks": "",
                            "tools": [],
                        }
                        if image_root:
                            try:
                                payload["ref_images"] = _collect_reference_images_dynamic(qa, image_root, steps_sorted)
                            except Exception:
                                payload["ref_images"] = []
                        aggregated.append({
                            "id": wid,
                            "score": None,
                            "payload": payload,
                            "_ptype": "workflows",
                        })

                # 回傳「非工作流類型 + 各 wid 的單筆 workflows」
                hits = others + aggregated

        print(f"[SRCH] {len(hits)} hits after client-side type filter (only_images={only_images})", flush=True)
        return hits

    if not pdf_base_filter or pdf_base_filter == "不指定":
        return _run({})

    hits = _run({"pdf_base": pdf_base_filter})
    if not hits:
        print("[SRCH] fallback to pdf_name", flush=True)
        hits = _run({"pdf_name": pdf_base_filter})
    return hits

# ---------------- 渲染 ----------------
def _render_ui(
    hits: List[Dict[str, Any]],
    image_root: str,
    query: str,
    only_images: bool
) -> Tuple[str, List[Tuple[str, str]]]:
    lines: List[str] = []
    gallery: List[Tuple[str, str]] = []

    def _trunc(s: str, n: int = 180) -> str:
        s = (s or "").strip()
        return s if len(s) <= n else s[:n] + "…"

    for h in hits or []:
        p = (h or {}).get("payload") or {}
        ptype = (p.get("type") or "").lower()
        pdfb  = p.get("pdf_base") or _pdf_base(p.get("pdf_name", ""))
        page  = p.get("page_name", "")

        if ptype == "image":
            full = _resolve_image_fullpath(image_root, p)
            if full:
                _, _, short = (p.get("path", "")).partition("img/")
                caption = f"{pdfb} / {page} / {(short or os.path.basename(p.get('path','')))}"
                gallery.append((full, caption))
            title = (p.get("title") or "").strip() or "(無標題)"
            preview = (p.get("content") or p.get("text") or "").strip()
            lines.append(f"- **{pdfb} {page}**（圖）：{_trunc(title + ' ' + preview, 150)}")

        elif ptype == "workflows" and not only_images:
            title = (p.get("title") or p.get("doc_name") or "(無標題)").strip()
            tags  = [t for t in (p.get("tags") or []) if isinstance(t, str) and t.strip()]
            tag_str = f" 〔{', '.join(tags)}〕" if tags else ""
            steps = p.get("steps") or []
            step_lines = []
            for i, s in enumerate(steps, 1):
                if not isinstance(s, dict):
                    continue
                idx = s.get("index", i)
                content = (s.get("content") or "").strip()
                if content:
                    step_lines.append(f"{idx}. {content}")
            steps_md = "\n  " + "\n  ".join(step_lines) if step_lines else ""
            if not step_lines:
                steps_md = "\n  " + _trunc(p.get("content") or p.get("remarks") or "", 160)
            lines.append(f"- **{title}**{tag_str}  \n{steps_md}  \n_pdf: {pdfb} · type: workflow_aggregate_")

            # ★ 把引用圖片也加入 Gallery
            for pair in (p.get("ref_images") or []):
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    gallery.append((pair[0], pair[1]))

        elif (ptype == "page" or not ptype) and not only_images:
            text = (p.get("content") or p.get("text") or "").strip()
            lines.append(f"- **{pdfb} {page}**：{_trunc(text, 300)}")

        elif not only_images:
            text = (p.get("content") or p.get("text") or "").strip()
            if text:
                lines.append(f"- **{pdfb} {page}**（{ptype}）：{_trunc(text, 300)}")

    if only_images:
        header = f"### 圖片結果 Top-{len(gallery)}\n"
        body   = "\n".join(lines) if lines else "（沒有符合的圖片結果）"
    else:
        header = f"### 文字結果 Top-{len(lines)}\n"
        body   = "\n".join(lines) if lines else "（沒有符合的文字結果）"

    return header + ("\n" if header and body else "") + body, gallery

def _render_text_md(text_hits: List[Dict[str, Any]], query: str) -> str:
    if not text_hits:
        return "（沒有符合的文字結果）"

    def _trunc(s: str, n: int = 180) -> str:
        s = (s or "").strip()
        return s if len(s) <= n else s[:n] + "…"

    lines = [f"### 文字結果 Top-{len(text_hits)}", ""]

    for h in text_hits:
        payload = h.get("payload") or {}
        ptype = (payload.get("type") or "").lower()

        pdf   = payload.get("pdf_name") or payload.get("pdf_base") or ""
        page  = payload.get("page_name") or ""
        score = h.get("score")
        score_s = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)

        if ptype == "workflows":
            title = (payload.get("title") or payload.get("doc_name") or "(無標題)").strip()
            tags  = [t for t in (payload.get("tags") or []) if isinstance(t, str) and t.strip()]
            tag_str = f" 〔{', '.join(tags)}〕" if tags else ""
            steps = payload.get("steps") or []
            steps_sorted = sorted(
                [s for s in steps if isinstance(s, dict)],
                key=lambda s: (s.get("index") is None, s.get("index") or 0)
            )
            step_lines = []
            for s in steps_sorted:
                idx = s.get("index")
                c = (s.get("content") or "").strip()
                if not c:
                    continue
                if idx is not None:
                    step_lines.append(f"{int(idx)}. {c}")
                else:
                    step_lines.append(f"- {c}")
            steps_md = "\n  " + "\n  ".join(step_lines) if step_lines else "\n  （此流程沒有可顯示的步驟）"
            lines.append(f"- **{title}**{tag_str}  \n{steps_md}  \n_pdf: {pdf} · type: workflow_aggregate_")

        elif ptype == "workflow_steps":
            title = (payload.get("title") or payload.get("doc_name") or "(無標題)").strip()
            idx   = payload.get("step_index")
            cprev = _trunc(payload.get("content") or "")
            lines.append(
                f"- **{title}**  \n"
                f"  步驟 {idx if idx is not None else ''}: {cprev}  \n"
                f"  _pdf: {pdf} · type: workflow_step · score: {score_s}_"
            )

        elif ptype == "image":
            t = (payload.get("title") or "").strip() or "(無標題)"
            c = _trunc(payload.get("content") or payload.get("text") or "")
            img_idx = payload.get("image_index")
            idx_str = f" · img#{img_idx}" if img_idx is not None else ""
            page_str = f"page: {page}" if page else "page: -"
            lines.append(f"- **{t}**  \n  {c}  \n  _pdf: {pdf} · {page_str}{idx_str} · score: {score_s}_")

        else:
            t = (payload.get("title") or "").strip() or "(無標題)"
            c = _trunc(payload.get("content") or payload.get("text") or "")
            page_str = f"page: {page}" if page else f"type: {ptype or 'page'}"
            lines.append(f"- **{t}**  \n  {c}  \n  _pdf: {pdf} · {page_str} · score: {score_s}_")

    return "\n".join(lines)

def _render_images_gallery(image_hits: List[Dict[str, Any]], image_root: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for h in image_hits:
        p = h.get("payload") or {}
        full = _resolve_image_fullpath(image_root, p)
        if not full:
            continue
        pdf = p.get("pdf_base") or _pdf_base(p.get("pdf_name",""))
        page = p.get("page_name","")
        _, _, short = (p.get("path","")).partition("img/")
        caption = f"{pdf} / {page} / {(short or os.path.basename(p.get('path','')))}"
        items.append((full, caption))
    return items

# ---------------- 工具工廠：產四個 @tool 與 UI map ----------------
def make_qdrant_mm_tools(ctx: Any):
    """
    輸入一個具備屬性的物件 ctx（需有 qa/image_root/workflow_root/llm/caption_fn/ocr_fn），
    回傳：
      - tools: List[BaseTool] 供 agent 註冊
      - tool_api: Dict[str, BaseTool] 供 UI 直接 .invoke()
    """
    # ✅ 在這裡完成 GPT caption 的 wiring（若呼叫方還沒設）
    if not hasattr(ctx, "caption_fn") or ctx.caption_fn is None:
        try:
            gpt = GPT41_model(qdrant=ctx.qa)
            ctx.gpt_caption = gpt
            ctx.caption_fn = make_gpt_caption_fn(gpt)
            print("[TOOLS] caption_fn wired to GPT-4o compact caption.", flush=True)
        except Exception as e:
            print(f"[TOOLS] GPT caption wiring failed: {e}", flush=True)
            ctx.caption_fn = (lambda _p: "")

    if not hasattr(ctx, "ocr_fn") or ctx.ocr_fn is None:
        ctx.ocr_fn = (lambda _p: "")

    @tool
    def text_to_text_ui(query: str, pdf_base: str = "不指定", top_k: int = 12) -> Dict[str, Any]:
        """文搜文（UI 版）。回傳 {"tab1_result_markdown": str, "tab1_result_img": list|None}"""
        try:
            hits = _service_search(ctx.qa, query, pdf_base_filter=pdf_base, only_images=False, top_k=top_k, image_root=ctx.image_root)
            md, gal = _render_ui(hits, ctx.image_root, query, only_images=False)
            return {"tab1_result_markdown": md, "tab1_result_img": (gal or None)}
        except Exception as e:
            return {"tab1_result_markdown": f"❌ 檢索錯誤：{e}", "tab1_result_img": None}

    @tool
    def text_to_image_ui(query: str, pdf_base: str = "不指定", top_k: int = 12) -> Dict[str, Any]:
        """文搜圖（UI 版）。回傳 {"tab1_result_markdown": str, "tab1_result_img": list|None}"""
        try:
            hits = _service_search(ctx.qa, query, pdf_base_filter=pdf_base, only_images=True, top_k=top_k, image_root=ctx.image_root)
            md, gal = _render_ui(hits, ctx.image_root, query, only_images=True)
            return {"tab1_result_markdown": md, "tab1_result_img": (gal or None)}
        except Exception as e:
            return {"tab1_result_markdown": f"❌ 檢索錯誤：{e}", "tab1_result_img": None}

    @tool
    def image_to_text(image_path: str, pdf_base: str = "不指定", top_k: int = 12) -> Dict[str, Any]:
        """圖搜文：圖片→Caption/OCR→文字查詢→文搜文。回傳 {"query": str, "debug": dict, "results": list}"""
        try:
            q, dbg = build_query_from_image(image_path, ctx.caption_fn, ctx.ocr_fn)
            dbg["caption_provider"] = "gpt-4o-compact" if hasattr(ctx, "gpt_caption") else "custom"
            hits = _service_search(ctx.qa, q, pdf_base_filter=pdf_base, only_images=False, top_k=top_k, image_root=ctx.image_root)
            return {"query": q, "debug": dbg, "results": hits}
        except Exception as e:
            return {"query": "", "debug": {"error": str(e)}, "results": []}

    @tool
    def image_to_image(image_path: str, pdf_base: str = "不指定", top_k: int = 12) -> Dict[str, Any]:
        """圖搜圖：用 CLIP 視覺向量直接比圖"""
        try:
            img_vec = ctx.qa.get_image_embedding_from_file(image_path)
            if not img_vec:
                return {"query": "", "debug": {"error": "image embedding failed"}, "results": []}

            flt = {}
            if pdf_base and pdf_base != "不指定":
                flt["pdf_base"] = pdf_base
            flt["type"] = "image"  # 只要圖片

            pts = ctx.qa.retrival(
                query_text=None,
                filters=flt,
                top_k=top_k,
                vector_name="image",
                raw_query_vector=img_vec
            ) or []

            return {"query": "(image embedding)", "debug": {"using": "image"}, "results": [
                {"id": p.get("id"), "score": p.get("score", 0.0), "payload": p} for p in pts
            ]}
        except Exception as e:
            return {"query": "", "debug": {"error": str(e)}, "results": []}

    @tool
    def search_both_ui(query: Optional[str] = None, image_path: Optional[str] = None,
                       pdf_base: str = "不指定", top_k_each: int = 5) -> Dict[str, Any]:
        """
        混合搜尋：同時回傳文字 Top-K 與圖片 Top-K。
        """
        try:
            used_query = (query or "").strip()
            if image_path and not used_query:
                used_query, _ = build_query_from_image(image_path, ctx.caption_fn, ctx.ocr_fn)

            text_hits = _service_search(ctx.qa, used_query, pdf_base_filter=pdf_base, only_images=False, top_k=top_k_each, image_root=ctx.image_root)
            img_hits  = _service_search(ctx.qa, used_query, pdf_base_filter=pdf_base, only_images=True,  top_k=top_k_each, image_root=ctx.image_root)

            md_text = _render_text_md(text_hits, used_query)
            gal = _render_images_gallery(img_hits, ctx.image_root)

            prefix = f"**實際查詢（圖→文）**：{used_query}\n\n" if image_path else ""
            md = prefix + md_text + "\n\n" + (f"### 圖片結果 Top-{len(gal)}\n" if gal else "（沒有符合的圖片結果）")

            return {"tab1_result_markdown": md, "tab1_result_img": (gal or None)}
        except Exception as e:
            return {"tab1_result_markdown": f"❌ 檢索錯誤：{e}", "tab1_result_img": None}

######################################### Tools #########################################
    tools = [text_to_text_ui, text_to_image_ui, image_to_text, image_to_image, search_both_ui]
    tool_api = {
        "text_to_text_ui": text_to_text_ui,
        "text_to_image_ui": text_to_image_ui,
        "image_to_text": image_to_text,
        "image_to_image": image_to_image,
        "search_both_ui": search_both_ui,
    }
    return tools, tool_api
