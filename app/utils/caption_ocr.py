# caption_ocr.py
from typing import Optional
import re

def build_query_from_image(
    image_path: str,
    caption_fn,  # (image_path) -> str     你之後可換 GPT-4o / Florence / BLIP2...
    ocr_fn,      # (image_path) -> str     你之後可換 PaddleOCR / Tesseract...
    max_len: int = 256
) -> tuple[str, dict]:
    """
    產生給向量檢索用的『緊湊查詢文字』。回傳 (query_text, debug_meta)
    """
    cap = (caption_fn(image_path) or "").strip()
    ocr = (ocr_fn(image_path) or "").strip()

    # 把常見多餘空白/換行壓平
    cap = re.sub(r"\s+", " ", cap)
    ocr = re.sub(r"\s+", " ", ocr)

    # 簡單融合策略：Caption 為主，OCR 關鍵詞輔助（你可改成權重或關鍵詞抽取）
    query_text = f"{cap}. Keywords: {ocr}" if ocr else cap
    query_text = query_text[:max_len]

    debug_meta = {"caption": cap, "ocr": ocr, "final_query": query_text}
    return query_text, debug_meta
