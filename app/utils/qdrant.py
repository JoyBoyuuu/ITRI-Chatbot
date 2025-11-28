# app/utils/qdrant.py  （整段覆蓋）

import os
import uuid
import re
import math
from typing import TypedDict, List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv
from tqdm import tqdm
from openai import AzureOpenAI
from qdrant_client.http import models as M
        
from qdrant_client import QdrantClient
# ✅ 統一使用 http.models，避免不同命名空間混用造成型別不相容
from qdrant_client.http import models
from qdrant_client.http.models import (
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchText,
    Range,
    IsEmptyCondition,
    VectorParams,
)

from app.utils.logger import SingletonLogger
log = SingletonLogger.get_logger()

load_dotenv(override=True)


class JsonPage(TypedDict):
    text: str
    translated_text: str
    image: str  # 實務上 upsert_json() 用的是 image_list；保留原註解即可


class Qdrant_AI_Search:
    """
    - 自動偵測 collection 是否為「具名向量」（e.g. {"text":768,"image":512}）
      或「未命名單向量」（e.g. size=1536），並在 upsert / 檢索時做相容處理。
    - 檢索遇到 "requires specified vector name" 會自動 fallback 使用 using='text' 再試一次。
    """

    def __init__(self, COLLECTION_NAME: str = "LDI", recreate: bool = False):
        self.COLLECTION_NAME: str = COLLECTION_NAME

        # ---- Azure OpenAI (text embedding) ----
        self.OpenAI_client: AzureOpenAI = AzureOpenAI(
            azure_endpoint=os.getenv("t3_large_endpoint"),
            api_key=os.getenv("t3_large_api_key"),
            api_version=os.getenv("t3_large_api_version"),
        )
        self.embedding_model: str = os.getenv("t3_large_model")

        # ---- Qdrant ----
        self.Qdrant_client: QdrantClient = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=float(os.getenv("QDRANT_TIMEOUT", "60")),
        )

        exists = self.Qdrant_client.collection_exists(self.COLLECTION_NAME)
        if exists and recreate:
            print(f"Collection '{self.COLLECTION_NAME}' 已存在，刪除並重新建立 Collection")
            self.Qdrant_client.delete_collection(self.COLLECTION_NAME)
            self._create_collection()
        elif exists and not recreate:
            print(f"Collection '{self.COLLECTION_NAME}' 已存在，保留原資料。")
        else:
            print(f"Collection '{self.COLLECTION_NAME}' 不存在，建立新的 Collection")
            self._create_collection()

        # 緩存 collection 的向量 schema
        self._schema_is_named, self._named_dims = self._inspect_vector_schema()
        if self._schema_is_named:
            print(f"[Qdrant] 具名向量: {self._named_dims}")
        else:
            print(f"[Qdrant] 未命名單向量")

    # ------------------------ 基礎 ------------------------

    def _inspect_vector_schema(self) -> Tuple[bool, Dict[str, int]]:
        """
        回傳:
          (is_named, named_dims)
          - is_named=True  → named_dims 例: {"text":768,"image":512}（keys為可用 using）
          - is_named=False → named_dims={}（單向量）
        """
        try:
            info = self.Qdrant_client.get_collection(self.COLLECTION_NAME)
        except Exception as e:
            log.error(f"讀取 collection info 失敗：{e}")
            return False, {}

        # qdrant_client >= 1.8: info.vectors 可能是 dict 或 VectorParams
        vecs = getattr(info, "vectors", None)
        if isinstance(vecs, dict):  # 具名
            dims = {}
            for name, vp in vecs.items():
                if isinstance(vp, VectorParams):
                    dims[name] = int(vp.size)
            return True, dims
        elif isinstance(vecs, VectorParams):  # 未命名
            return False, {}
        else:
            # 其他版本相容處理
            try:
                if hasattr(vecs, "config") and isinstance(vecs.config, dict):
                    dims = {k: int(v.size) for k, v in vecs.config.items()}
                    return True, dims
            except Exception:
                pass
            return False, {}

    def _create_collection(self) -> None:
        """
        建立「具名向量：僅 text」的 collection（未來若要 image 可再擴充）。
        相容舊資料：若你不打算重建，這段不會執行。
        """
        test_embedding = self.get_embedding("testing dim") or []
        text_dim = len(test_embedding)
        if text_dim <= 0:
            raise RuntimeError("無法取得 text embedding 維度，請檢查 Azure OpenAI 設定。")

        # 建立具名「text」向量（未來要 image 再擴充）
        self.Qdrant_client.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config={"text": models.VectorParams(distance=models.Distance.COSINE, size=text_dim)},
            optimizers_config=models.OptimizersConfigDiff(memmap_threshold=20000),
            hnsw_config=models.HnswConfigDiff(on_disk=True, m=16, ef_construct=100),
        )

    # ------------------------ Embeddings ------------------------

    def get_embedding(self, text: str) -> List[float]:
        try:
            response = self.OpenAI_client.embeddings.create(input=text or "", model=self.embedding_model)
            return response.data[0].embedding
        except Exception as e:
            log.error(f"Embedding 失敗：{e}")
            return []

    def get_embedding_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        all_vectors: List[List[float]] = []
        texts = [t if isinstance(t, str) else "" for t in (texts or [])]
        for i in tqdm(range(0, len(texts), batch_size), desc="分批 embedding"):
            batch_texts = texts[i:i + batch_size]
            try:
                response = self.OpenAI_client.embeddings.create(input=batch_texts, model=self.embedding_model)
                all_vectors.extend([item.embedding for item in response.data])
            except Exception as e:
                log.error(f"批次 {i}~ 的 embedding 失敗：{e}")
                # 保長度：用空向量佔位
                if all_vectors:
                    dim = len(all_vectors[0])
                else:
                    dim = len(self.get_embedding("probe") or [])
                    if dim <= 0:
                        dim = 1536
                all_vectors.extend([[0.0] * dim for _ in batch_texts])
        return all_vectors

    # ------------------------ Upsert ------------------------

    def _wrap_vectors_for_schema(self, text_vec: List[float]) -> Dict[str, List[float]] | List[float]:
        """
        依目前 collection schema 包裝向量：
        - 若為具名：至少提供 {"text": text_vec}。
          若 collection 也定義了 'image'，為了能上傳，補零向量（長度依 schema）。
        - 若為未命名：直接回傳 list。
        """
        if not self._schema_is_named:
            return text_vec  # 未命名單向量

        out = {"text": text_vec}
        # 若 collection 有 image 槽位，而且你沒算 image 向量，就補零
        if "image" in self._named_dims and "image" not in out:
            out["image"] = [0.0] * int(self._named_dims["image"])
        return out

    def upsert_points_batch(self, points: List[PointStruct], batch_size: int = 100) -> None:
        from time import sleep
        for i in tqdm(range(0, len(points), batch_size), desc="分批上傳 Qdrant"):
            batch = points[i:i + batch_size]
            for attempt in range(1, 4):
                try:
                    self.Qdrant_client.upsert(collection_name=self.COLLECTION_NAME, points=batch)
                    break
                except Exception as e:
                    if attempt >= 3:
                        print(f"❌ 第 {i} 批上傳失敗: {e}")
                    else:
                        sleep(1.2 ** attempt)

    def upsert_json(self, input_json: Dict[str, JsonPage], pdf_name: str) -> str:
        text_inputs: List[str] = []
        text_meta: List[Dict[str, Any]] = []
        image_inputs: List[str] = []
        image_meta: List[Dict[str, Any]] = []

        # 收集文字
        for page_name, page_value in (input_json or {}).items():
            page_text = " ".join([
                page_value.get("text", "") or "",
                page_value.get("translated_text", "") or ""
            ]).strip()
            if page_text:
                text_inputs.append(page_text)
                text_meta.append({
                    "type": "page",
                    "pdf_name": pdf_name,
                    "page_name": page_name,
                    "text": page_value.get("text", "") or "",
                    "content": page_value.get("translated_text", "") or "",
                })

            # image_list：延用你原本的結構
            for idx, img in enumerate(page_value.get("image_list", []) or []):
                image_text = " ".join([img.get("title", "") or "", img.get("content", "") or ""]).strip()
                image_inputs.append(image_text)
                image_meta.append({
                    "type": "image",
                    "pdf_name": pdf_name,
                    "page_name": page_name,
                    "image_index": idx,
                    "path": img.get("path", "") or "",
                    "title": img.get("title", "") or "",
                    "content": img.get("content", "") or "",
                })

        # 向量
        print("取得 page 向量")
        text_vecs = self.get_embedding_batch(text_inputs, batch_size=100) if text_inputs else []
        print("取得 image 文本向量")
        image_vecs = self.get_embedding_batch(image_inputs, batch_size=100) if image_inputs else []

        # Points：依 schema 包裝 vectors
        text_points: List[PointStruct] = []
        for meta, tvec in zip(text_meta, text_vecs):
            vectors = self._wrap_vectors_for_schema(tvec)
            text_points.append(PointStruct(id=uuid.uuid4().int >> 64, vector=vectors, payload=meta))

        image_points: List[PointStruct] = []
        for meta, ivec in zip(image_meta, image_vecs):
            vectors = self._wrap_vectors_for_schema(ivec)
            image_points.append(PointStruct(id=uuid.uuid4().int >> 64, vector=vectors, payload=meta))

        if text_points:
            self.upsert_points_batch(text_points)
            log.info(f"已將 {len(text_points)} 筆文字頁面資料上傳至 Qdrant")
        if image_points:
            self.upsert_points_batch(image_points)
            log.info(f"已將 {len(image_points)} 筆圖片資料上傳至 Qdrant")

        return f"已上傳 page={len(text_points)}、image={len(image_points)} 至 {self.COLLECTION_NAME}（pdf_name={pdf_name}）"

    # ------------------------ Retrieval ------------------------

    @staticmethod
    def _build_filter(filters: Optional[Dict[str, Any]] = None) -> Optional[Filter]:
        """
        支援三種寫法：
        1) 簡寫：{"type":"text", "pdf_name":"xxx.pdf"}
        2) 進階：{"must":[...], "should":[...], "must_not":[...]}  # 直接傳 Qdrant 結構
        3) full-text：{"content__text":"driver error"}            # 需先建 text index
        4) 排空：{"caption__isempty": True}
        5) range：{"page_index__range": {"gte": 3, "lte": 10}}
        """
        if not filters:
            return None

        # 直接傳 Qdrant Filter 結構的情況
        if any(k in filters for k in ("must", "should", "must_not")):
            return Filter(
                must=filters.get("must"),
                should=filters.get("should"),
                must_not=filters.get("must_not"),
            )

        must = []
        for k, v in filters.items():
            if v is None or v == "":
                continue
            if k.endswith("__text"):  # full-text
                key = k[:-6]
                must.append(FieldCondition(key=key, match=MatchText(text=str(v))))
            elif k.endswith("__isempty"):
                key = k[:-9]
                must.append(IsEmptyCondition(is_empty=True, key=key))
            elif k.endswith("__range") and isinstance(v, dict):
                key = k[:-7]
                must.append(FieldCondition(key=key, range=Range(**v)))
            else:
                must.append(FieldCondition(key=k, match=MatchValue(value=v)))

        return Filter(must=must) if must else None

    @staticmethod
    def _keyword_cov(text: str, query: str) -> float:
        # 輕量關聯分：命中比例
        if not (text and query):
            return 0.0
        toks_q = set(re.findall(r"[A-Za-z0-9_\-\.]+", query.lower()))
        toks_t = set(re.findall(r"[A-Za-z0-9_\-\.]+", text.lower()))
        toks_q = {w for w in toks_q if len(w) >= 3}
        if not toks_q:
            return 0.0
        return len(toks_q & toks_t) / len(toks_q)

    @staticmethod
    def _src_from_payload(p: Dict[str, Any]) -> str:
        pdf = p.get("pdf_name") or p.get("pdf") or ""
        page = p.get("page_name") or p.get("page") or ""
        return f"（{pdf} {page}）".strip() if (pdf or page) else ""

    @staticmethod
    def _best_snippet(p: Dict[str, Any], query: str) -> Optional[str]:
        # 簡版片段抽取：content > text > summary > desc > caption > title
        for k in ("content", "text", "summary", "desc", "caption", "title"):
            v = p.get(k)
            if isinstance(v, str) and v.strip():
                s = v.strip()
                if len(s) > 800 and query:
                    # 針對長文做窗口裁切（關鍵詞附近）
                    low = s.lower()
                    toks = [w for w in set(re.findall(r"[A-Za-z0-9_\-\.]+", query.lower())) if len(w) >= 3]
                    pos = min((low.find(w) for w in toks if low.find(w) != -1), default=-1)
                    if pos != -1:
                        half = 400
                        a = max(0, pos - half)
                        b = min(len(s), pos + half)
                        s = s[a:b].strip()
                return s
        return None

    def retrival(
        self,
        query_text: Optional[str],
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        *,
        vector_name: str = "text",
        raw_query_vector: Optional[List[float]] = None,
        overfetch_ratio: float = 3.0,              # 超取比
        exact: bool = False,                       # 是否 exact 搜尋
        hnsw_ef: int = 256,                        # HNSW ef
        return_fields: Tuple[str, ...] = ("id", "score", "vector_name", "payload", "source", "snippet"),
    ) -> List[Dict[str, Any]]:
        """
        強化版通用檢索：
        - 具名向量："text"(3072) / "image"(512)；text 可自動取 embedding，其餘需 raw_query_vector
        - filters：支援 must/should/must_not、text match、range、is_empty
        - 超取再重排：先取 top_k*overfetch_ratio，再用簡單關聯分重排
        - 統一回傳格式：每筆含 id/score/source/snippet，方便前端直接用
        """
        # 0) 檢查向量
        q = (query_text or "").strip()
        if raw_query_vector is not None:
            query_vec = raw_query_vector
        else:
            if vector_name != "text":
                log.warning("retrival：非 text 模態但未提供 raw_query_vector；直接回空。")
                return []
            if not q:
                log.warning("retrival：空白 query_text；直接回空。")
                return []
            query_vec = self.get_embedding(q)

        if not query_vec:
            log.error("retrival 失敗：embedding 取得失敗或缺少 raw_query_vector")
            return []

        # 1) 構造 Filter
        query_filter = self._build_filter(filters)

        # 2) 查詢（超取）
        limit_fetch = max(top_k, int(math.ceil(top_k * float(overfetch_ratio))))

        def _do_query(using_name: Optional[str] = None):
            kwargs = dict(
                collection_name=self.COLLECTION_NAME,
                query=query_vec,
                limit=limit_fetch,
                with_payload=True,
                with_vectors=False,
                query_filter=query_filter,
                search_params=models.SearchParams(hnsw_ef=hnsw_ef, exact=exact),
            )
            if using_name:
                kwargs["using"] = using_name
            return self.Qdrant_client.query_points(**kwargs)

        try:
            if self._schema_is_named:
                results = _do_query(using_name=(vector_name or "text"))
            else:
                results = _do_query(using_name=None)
        except Exception as e:
            msg = str(e).lower()
            # 若後端提示需要指定 vector name，就再用 using='text' 試一次
            if "requires specified vector name" in msg or "available names" in msg:
                try:
                    log.warning("Qdrant 查詢重試：改用 using='text'")
                    results = _do_query(using_name="text")
                except Exception as e2:
                    log.error(f"Qdrant 檢索失敗（fallback 也失敗）：{e2}")
                    return []
            else:
                log.error(f"Qdrant 檢索失敗：{e}")
                return []

        # 3) 正規化（帶回 id/score/payload）
        items: List[Dict[str, Any]] = []
        pts = getattr(results, "points", None) or getattr(results, "result", None) or []
        for pt in pts:
            try:
                payload = pt.payload or {}
                score = float(getattr(pt, "score", payload.get("score", 0.0)) or 0.0)
                pid = getattr(pt, "id", None) or payload.get("id")
                src = self._src_from_payload(payload)
                snippet = self._best_snippet(payload, q)
                items.append({
                    "id": pid,
                    "score": score,
                    "vector_name": vector_name,
                    "payload": payload,
                    "source": src,
                    "snippet": snippet,
                })
            except Exception as ex:
                log.warning(f"retrival: normalize point failed: {ex}")

        if not items:
            return []

        # 4) 簡單 re-rank（向量分 + 關聯分融合）
        def _rank_key(it):
            rel = self._keyword_cov((it.get("snippet") or it["payload"].get("content") or "")[:2000], q)
            return (0.85 * it["score"] + 0.15 * rel)

        items.sort(key=_rank_key, reverse=True)
        out = items[:top_k]

        # 5) 只保留需要的欄位（若有）
        if return_fields:
            trimmed = []
            for it in out:
                trimmed.append({k: it.get(k) for k in return_fields if k in it})
            return trimmed
        return out

    # 新增：專門處理「某本手冊 + 某一頁」的 helper
    def search_manual_page(
        self,
        manual_hint: Optional[str],
        page_no: int,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        手冊 + 頁碼 專用查詢：
        - manual_hint: 不必是完整 pdf_name，只要包含關鍵字（如 "preclean chamber"）即可。
        - page_no: 阿拉伯數字頁碼（例如 50）。上層可以先把「第五十頁」轉成 50 再丟進來。
        """
        if not page_no:
            return []

        # 查詢文字給 embedding 用，順便增加語意訊息
        q = f"page {page_no} {manual_hint or ''}".strip()

        must: List[FieldCondition] = [
            FieldCondition(key="type", match=MatchValue(value="page")),
            # page_name 有建 text index，"Page 50" 這種字串也能被 text match 到
            FieldCondition(key="page_name", match=MatchText(text=str(page_no))),
        ]

        should: List[FieldCondition] = []
        if manual_hint:
            # 利用 pdf_name 的 text index 模糊鎖定哪一本手冊
            should.append(FieldCondition(key="pdf_name", match=MatchText(text=str(manual_hint))))

        filter_struct: Dict[str, Any] = {"must": must}
        if should:
            filter_struct["should"] = should

        return self.retrival(
            query_text=q,
            filters=filter_struct,
            top_k=top_k,
            overfetch_ratio=2.0,  # 稍微超取，再交給 retrival() 自己 re-rank
        )

    # ------------------------ 單次查詢（舊） ------------------------

    def _search_once(self, query_text: str, *, filters: Optional[Dict[str, str]] = None, top_k: int = 20):
        qvec = self.get_embedding(query_text)
        if not qvec:
            return []
        query_filter = None
        if filters:
            must = []
            for k, v in filters.items():
                if v:
                    must.append(FieldCondition(key=k, match=MatchValue(value=v)))
            if must:
                query_filter = Filter(must=must)

        def _do(using_name: Optional[str] = None):
            kwargs = dict(
                collection_name=self.COLLECTION_NAME,
                query=qvec,
                limit=max(1, int(top_k)),
                with_payload=True,
                with_vectors=False,
                query_filter=query_filter,
                search_params=models.SearchParams(hnsw_ef=256, exact=False),
            )
            if using_name:
                kwargs["using"] = using_name
            return self.Qdrant_client.query_points(**kwargs)

        try:
            if self._schema_is_named:
                res = _do(using_name="text")
            else:
                res = _do()
        except Exception as e:
            log.error(f"_search_once 失敗：{e}")
            return []

        return [pt.payload or {} for pt in res.points]
    
# --- 放在 Qdrant_AI_Search 類別裡 ---

    def fetch_by_filter_only(self, flt: dict, limit: int = 10):
        """
        純 payload filter 查詢（不做向量搜尋），回傳格式盡量貼齊 retrival() 的 item 形狀。
        """

        try:
            res = self.Qdrant_client.scroll(
                collection_name=self.COLLECTION_NAME,
                scroll_filter=m.Filter(**flt),
                with_payload=True,
                with_vectors=False,
                limit=limit,
            )
            pts = getattr(res, "points", []) or []
            out = []
            for pt in pts:
                out.append({
                    "id": getattr(pt, "id", None),
                    "score": 1.0,                    # 沒有向量分，給定常數分
                    "vector_name": "text",
                    "payload": pt.payload or {},
                    "source": f"（{(pt.payload or {}).get('pdf_name','')} {(pt.payload or {}).get('page_name','')}）",
                    "snippet": (pt.payload or {}).get("content") or (pt.payload or {}).get("text") or "",
                })
            return out
        except Exception as e:
            log.warning(f"fetch_by_filter_only failed: {e}")
            return []

    def search_manual_page(self, manual_kw: str | None, page_no: int, top_k: int = 5):
        """
        指定手冊 + 指定頁的精準搜尋。
        - page_name 允許：'Page 42' / '42' 皆可（靠 text index + value 兩種路徑）
        - manual_kw 可傳 None（只比頁碼）
        """
        should = [
            {"key": "page_name", "match": {"text": f"Page {page_no}"}},
            {"key": "page_name", "match": {"text": str(page_no)}},
            {"key": "page_name", "match": {"value": f"Page {page_no}"}},
            {"key": "page_name", "match": {"value": str(page_no)}},
            {"key": "page_name", "match": {"value": int(page_no)}},
        ]
        if manual_kw and manual_kw.strip():
            # 模糊命中手冊名
            should.append({"key": "pdf_name", "match": {"text": manual_kw.strip()}})

        flt = {
            "must": [
                {"key": "type", "match": {"value": "page"}},
            ],
            "should": should,
            "should_count": 1
        }
        # 只用 filter 取最穩（scroll）；取不到再用 retrival 當備援
        hits = self.fetch_by_filter_only(flt, limit=top_k)
        if hits:
            return hits
        # 備援：給個短 query 讓 retrival 走過 embedding，但靠 filter 縮範圍
        return self.retrival(f"page {page_no}", filters=flt, top_k=top_k) or []



    # ------------------------ RRF 與 LLM（保留你的實作） ------------------------

    @staticmethod
    def _rrf_merge(list_of_lists: List[List[Dict[str, Any]]], k: int = 10) -> List[Dict[str, Any]]:
        from collections import defaultdict
        scores = defaultdict(float)
        keep = {}
        for lst in list_of_lists:
            for rank, p in enumerate(lst, 1):
                key = (p.get("type"), p.get("pdf_name"), p.get("page_name"), p.get("path"))
                scores[key] += 1.0 / (60.0 + rank)
                if key not in keep:
                    keep[key] = p
        ranked = sorted(keep.items(), key=lambda kv: scores[kv[0]], reverse=True)
        return [keep[k] for k, _ in ranked[:k]]

    def _llm_subqueries(self, gpt, query: str) -> List[str]:
        return [query]  # 先保守，不動你原本複雜流程

    def _llm_rerank(self, gpt, query: str, candidates: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        return candidates[:top_k]


    # ------------------------ retrival（舊版，保留註解供參考） ------------------------
    # def retrival(
    #     self,
    #     query_text: Optional[str],
    #     filters: Optional[Dict[str, str]] = None,
    #     top_k: int = 5,
    #     *,
    #     vector_name: str = "text",
    #     raw_query_vector: Optional[List[float]] = None
    # ) -> List[Dict[str, Any]]:
    #     """
    #     通用檢索：
    #       - 文字查詢（vector_name='text'）：給 query_text（內部算 text embedding）
    #       - 圖搜圖（vector_name='image'）：給 raw_query_vector=圖片向量
    #     filters 例：{"type":"image", "pdf_name":"..."}。
    #     相容具名/未命名兩種 collection。
    #     """
    #     # 1) 準備查詢向量
    #     if raw_query_vector is not None:
    #         query_vec = raw_query_vector
    #     else:
    #         if vector_name != "text":
    #             log.error("retrival：非 text 模態但未提供 raw_query_vector")
    #             return []
    #         query_vec = self.get_embedding(query_text or "")
    #     if not query_vec:
    #         log.error("retrival 失敗：embedding 取得失敗或缺少 raw_query_vector")
    #         return []
    #
    #     # 2) 準備 Filter
    #     query_filter = None
    #     if filters:
    #         must = []
    #         for key, value in filters.items():
    #             if value is None or value == "":
    #                 continue
    #             must.append(FieldCondition(key=key, match=MatchValue(value=value)))
    #         if must:
    #             query_filter = Filter(must=must)
    #
    #     # 3) 執行查詢
    #     def _do_query(using_name: Optional[str] = None):
    #         kwargs = dict(
    #             collection_name=self.COLLECTION_NAME,
    #             query=query_vec,
    #             limit=max(1, int(top_k)),
    #             with_payload=True,
    #             with_vectors=False,
    #             query_filter=query_filter,
    #             search_params=models.SearchParams(hnsw_ef=256, exact=False),
    #         )
    #         if using_name:
    #             kwargs["using"] = using_name
    #         return self.Qdrant_client.query_points(**kwargs)
    #
    #     try:
    #         if self._schema_is_named:
    #             # 具名向量：明確指定 using（預設 'text'）
    #             results = _do_query(using_name=(vector_name or "text"))
    #         else:
    #             # 未命名：不得傳 using
    #             results = _do_query(using_name=None)
    #     except Exception as e:
    #         msg = str(e)
    #         # 若後端提示需要指定 vector name，就再用 using='text' 試一次
    #         if "requires specified vector name" in msg.lower() or "available names" in msg.lower():
    #             try:
    #                 log.warning("Qdrant 查詢重試：改用 using='text'")
    #                 results = _do_query(using_name="text")
    #             except Exception as e2:
    #                 log.error(f"Qdrant 檢索失敗（fallback 也失敗）：{e2}")
    #                 return []
    #         else:
    #             log.error(f"Qdrant 檢索失敗：{e}")
    #             return []
    #
    #     # 4) 正規化回傳 payload
    #     try:
    #         return [pt.payload or {} for pt in results.points]
    #     except Exception:
    #         pts = []
    #         data = getattr(results, "points", None) or getattr(results, "result", None) or []
    #         for it in data:
    #             if hasattr(it, "payload"):
    #                 pts.append(it.payload or {})
    #             elif isinstance(it, dict):
    #                 pts.append(it.get("payload") or it)
    #         return pts
