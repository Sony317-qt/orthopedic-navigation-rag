"""
骨科导航 RAG 模块 v4 - 商业化级别检索策略
特性：
  1. 增强metadata提取（关键词、实体、语义标签）
  2. 智能查询分析（意图识别、问题类型检测）
  3. 多路召回：关键词 + 向量 + metadata匹配
  4. 重排序：基于metadata的相似度计算
  5. 智能过滤：问题类型匹配、实体匹配
"""
from __future__ import annotations

import os
import json
import pickle
import time
import hashlib
from typing import List, Optional, Tuple, Dict, Any

from docs_loader import load_directory, DocumentChunk, QueryAnalyzer

# 错误处理工具
from src.utils_orthopedic import (
    log, degradation, get_error_summary,
)

# 集中配置
from src.config import (
    CACHE_DIR, DOCS_DIR, CHUNKS_CACHE_PATH, VECTOR_DB_PATH,
    RETRIEVAL, EMBEDDING_CONFIG, CACHE_CONFIG,
    FILE_HASH_PATH,
)

# Redis 查询缓存（自动回退内存）
from src.session_store import QueryCache

# 从集中配置中读取参数
MAX_CHARS_PER_CHUNK = RETRIEVAL["max_chars_per_chunk"]
HYBRID_TOP_K = RETRIEVAL["hybrid_top_k"]
RERANK_TOP_K = RETRIEVAL["rerank_top_k"]
FINAL_TOP_K = RETRIEVAL["final_top_k"]
QUERY_CACHE_MAX = CACHE_CONFIG["query_cache_max"]

# 注册各组件的降级方案
degradation.register("docs_loader", fallback="empty_chunks")
degradation.register("faiss", fallback="keyword_only", dependencies=["embedding_model"])
degradation.register("embedding_model", fallback="no_vector")
degradation.register("cross_encoder", fallback="metadata_rerank")

# 查询结果缓存（Redis → 内存兜底）
_query_cache = QueryCache(ttl=3600, max_size=QUERY_CACHE_MAX)

# ── 嵌入模型（懒加载，网络不可用时静默回退） ──
_vector_db = None
_HF_AVAILABLE = None

def _check_hf_available() -> bool:
    global _HF_AVAILABLE
    if _HF_AVAILABLE is not None:
        return _HF_AVAILABLE

    # 设置环境变量让 HuggingFaceEmbeddings / CrossEncoder 走镜像
    mirror = EMBEDDING_CONFIG["hf_mirror"]
    os.environ["HF_ENDPOINT"] = mirror

    # 检查 HuggingFace 本地缓存（~/.cache/huggingface/hub/）
    # 如果模型已缓存，即使网络不通也能工作
    import os as _os
    hf_cache = _os.path.expanduser("~/.cache/huggingface/hub")
    model_hash = "models--sentence-transformers--all-MiniLM-L6-v2"
    if _os.path.exists(_os.path.join(hf_cache, model_hash)):
        _HF_AVAILABLE = True
        return True

    try:
        # DNS + TCP 连接检测（比 HTTP HEAD 更稳定，不被反爬）
        import socket
        host = mirror.split("://")[-1].split("/")[0]
        socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)
        _HF_AVAILABLE = True
    except Exception as e:
        log("WARN", "embedding_model",
            f"镜像 {mirror} 不可达 ({get_error_summary(e)})，"
            "将使用纯关键词检索（如本地有模型缓存仍可工作）")
        _HF_AVAILABLE = False
    return _HF_AVAILABLE


def _get_vector_db() -> Optional[object]:
    global _vector_db
    if _vector_db is not None:
        return _vector_db
    if not _check_hf_available():
        return None
    if os.path.exists(VECTOR_DB_PATH):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            from langchain_community.vectorstores import FAISS
            emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            _vector_db = FAISS.load_local(
                VECTOR_DB_PATH, emb, allow_dangerous_deserialization=True
            )
        except Exception:
            pass
    return _vector_db


def _build_vector_db(chunks: List[DocumentChunk]) -> bool:
    global _vector_db
    
    if not _check_hf_available():
        print("  ⚠ HuggingFace 不可达，跳过向量索引（使用纯关键词检索）")
        return False
    
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document
        
        print("  正在构建向量索引...")
        
        emb = [None]
        err = [None]
        def _load():
            try:
                emb[0] = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            except Exception as e:
                err[0] = e
        
        import threading
        t = threading.Thread(target=_load, daemon=True)
        t.start()
        t.join(timeout=15)
        if t.is_alive():
            print("  ⚠ 嵌入模型加载超时，跳过向量索引")
            return False
        if err[0]:
            raise err[0]
        if emb[0] is None:
            return False
        
        docs = []
        for chunk in chunks:
            meta = {
                "source": chunk.source,
                "heading": chunk.heading,
                "section_path": chunk.section_path,
                "heading_chain": " > ".join(chunk.heading_chain),
                "chunk_index": chunk.chunk_index,
                "doc_type": chunk.doc_type,
                "keywords": ",".join(chunk.keywords),
                "semantic_tags": ",".join(chunk.semantic_tags),
                "question_types": ",".join(chunk.question_types),
                "priority_score": chunk.priority_score,
            }
            docs.append(Document(page_content=chunk.text, metadata=meta))
        
        _vector_db = FAISS.from_documents(docs, emb[0])
        os.makedirs(os.path.dirname(VECTOR_DB_PATH), exist_ok=True)
        _vector_db.save_local(VECTOR_DB_PATH)
        print(f"  向量索引构建完成，共 {len(docs)} 个向量")
        return True
    except Exception as e:
        print(f"  ⚠ 向量索引构建失败（使用纯关键词检索）: {type(e).__name__}")
        _vector_db = None
        return False


# ── Cross-encoder 重排序 ──
_reranker_model = None
_reranker_failed = False

def _rerank_with_cross_encoder(query: str, candidates: List[Tuple[DocumentChunk, float]], top_k: int) -> Optional[List[Tuple[DocumentChunk, float]]]:
    """
    Cross-encoder 精排：对候选文档重新打分，替代粗排阶段的分数。
    
    返回带新分数的 (chunk, score) 列表，score 为 Cross-encoder 输出的相关性概率。
    加载失败或超时时返回 None，由调用方决定降级策略。
    """
    global _reranker_model, _reranker_failed
    if not candidates:
        return []
    if _reranker_failed:
        return None
    # 检查降级状态
    if degradation.get_level("cross_encoder") == degradation.LEVEL_FALLBACK:
        return None
    if _reranker_model is None and not _check_hf_available():
        log("WARN", "cross_encoder", "HuggingFace 不可达，跳过重排序")
        _reranker_failed = True
        degradation.record_failure("cross_encoder")
        return None
    
    try:
        if _reranker_model is None:
            from sentence_transformers import CrossEncoder
            log("INFO", "cross_encoder", "加载重排序模型（约 30s）...")
            import threading
            result = [None]
            err = [None]
            def _load():
                try:
                    # 设置缓存目录环境变量，让模型下载到指定位置
                    import os as _os
                    cache_dir = _os.path.join(_os.path.dirname(CACHE_DIR), ".model_cache")
                    _os.environ["SENTENCE_TRANSFORMERS_HOME"] = cache_dir
                    _os.environ["TRANSFORMERS_CACHE"] = cache_dir
                    result[0] = CrossEncoder(
                        "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    )
                except Exception as e:
                    err[0] = e
            t = threading.Thread(target=_load, daemon=True)
            t.start()
            t.join(timeout=120)
            if t.is_alive():
                log("WARN", "cross_encoder", "重排序模型加载超时，已禁用（可网络通畅时重试）")
                _reranker_failed = True
                degradation.record_failure("cross_encoder")
                return None
            if err[0]:
                raise err[0]
            if result[0] is None:
                _reranker_failed = True
                degradation.record_failure("cross_encoder")
                return None
            _reranker_model = result[0]
            log("INFO", "cross_encoder", "重排序模型加载完成")
        
        # 构建 query-doc 对，限制文本长度加速推理
        texts = [c.text[:512] for c, _ in candidates]
        pairs = [[query, text] for text in texts]
        scores = _reranker_model.predict(pairs, show_progress_bar=False)
        
        # 将候选与 Cross-encoder 分数配对并排序
        # Cross-encoder 分数越高表示相关性越强
        scored = [(chunk, float(score)) for (chunk, _), score in zip(candidates, scores)]
        scored.sort(key=lambda x: x[1], reverse=True)
        degradation.record_success("cross_encoder")
        return scored[:top_k]
    except Exception as e:
        log("ERROR", "cross_encoder", f"重排序失败: {get_error_summary(e)}")
        _reranker_failed = True
        degradation.record_failure("cross_encoder")
        return None


# ── 增强版检索策略 ──

def _keyword_search_with_metadata(chunks: List[DocumentChunk], query: str, query_analysis: Dict[str, Any], top_k: int) -> List[Tuple[DocumentChunk, float]]:
    """
    增强版关键词检索，结合metadata匹配
    返回带分数的结果列表
    """
    query_lower = query.lower()
    query_keywords = set(query_analysis['keywords'])
    query_entities = query_analysis['entities']
    query_question_type = query_analysis['question_type']
    query_intent = query_analysis['intent']
    
    # 提取中文双字词
    chn_bigrams = set()
    for i in range(len(query_lower) - 1):
        if all('\u4e00' <= c <= '\u9fff' for c in query_lower[i:i+2]):
            chn_bigrams.add(query_lower[i:i+2])
    query_keywords.update(chn_bigrams)
    
    if not query_keywords:
        return []
    
    results = []
    for chunk in chunks:
        score = 0.0
        text_lower = chunk.text.lower()
        
        # 1. 关键词匹配分数
        chunk_keywords = set(chunk.keywords)
        keyword_matches = query_keywords & chunk_keywords
        if keyword_matches:
            score += len(keyword_matches) / len(query_keywords) * 0.4
        
        # 2. 文本内容中的关键词匹配
        text_hits = sum(1 for w in query_keywords if w in text_lower)
        if text_hits > 0:
            score += text_hits / len(query_keywords) * 0.2
        
        # 3. 标题匹配
        heading_text = " > ".join(chunk.heading_chain).lower()
        heading_hits = sum(1 for w in query_keywords if w in heading_text)
        if heading_hits > 0:
            score += heading_hits / len(query_keywords) * 0.15
        
        # 4. 实体匹配
        entity_match_score = 0
        for entity_type, values in query_entities.items():
            if entity_type in chunk.entities:
                matches = set(values) & set(chunk.entities[entity_type])
                if matches:
                    entity_match_score += len(matches) / len(values)
        score += entity_match_score * 0.1
        
        # 5. 问题类型匹配
        if query_question_type in chunk.question_types:
            score += 0.1
        
        # 6. 语义标签匹配
        semantic_match = False
        if query_intent == 'setup':
            semantic_match = '操作指南' in chunk.semantic_tags or '设备维护' in chunk.semantic_tags
        elif query_intent == 'troubleshoot':
            semantic_match = '故障排除' in chunk.semantic_tags
        elif query_intent == 'calculation':
            semantic_match = '技术计算' in chunk.semantic_tags
        elif query_intent == 'information':
            semantic_match = '概念说明' in chunk.semantic_tags
        if semantic_match:
            score += 0.05
        
        # 7. 优先级分数加成
        score += chunk.priority_score * 0.1
        
        if score > 0:
            results.append((chunk, score))
    
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def _vector_search(query: str, top_k: int) -> List[Tuple[DocumentChunk, float]]:
    """FAISS 向量检索，返回带分数的结果列表"""
    # 检查降级状态
    faiss_level = degradation.get_level("faiss")
    if faiss_level in (degradation.LEVEL_FALLBACK, degradation.LEVEL_DISABLED):
        return []
    
    db = _get_vector_db()
    if db is None:
        return []
    
    try:
        docs_and_scores = db.similarity_search_with_score(query, k=top_k)
        results = []
        for doc, score in docs_and_scores:
            meta = doc.metadata
            path = meta.get("section_path", "")
            chunk = DocumentChunk(
                text=doc.page_content,
                source=meta.get("source", ""),
                heading_chain=path.split(" > ") if path else [],
                doc_type=meta.get("doc_type", ""),
            )
            # 转换分数（FAISS返回的是距离，越小越好）
            results.append((chunk, max(0, 1.0 - score / 2)))
        degradation.record_success("faiss")
        return results
    except Exception as e:
        log("ERROR", "faiss", f"向量检索失败: {get_error_summary(e)}")
        degradation.record_failure("faiss")
        return []


def _hybrid_search(chunks: List[DocumentChunk], query: str, query_analysis: Dict[str, Any], top_k: int) -> List[Tuple[DocumentChunk, float]]:
    """
    多路召回融合策略：
    - 关键词检索（带metadata匹配）
    - 向量检索
    - 结果融合去重，加权合并
    """
    # 关键词检索（权重0.6）
    kw_results = _keyword_search_with_metadata(chunks, query, query_analysis, top_k)
    
    # 向量检索（权重0.4）
    vec_results = _vector_search(query, top_k)
    
    # 融合结果
    seen = {}
    for chunk, score in kw_results:
        seen[id(chunk)] = (chunk, score * 0.6)
    
    for chunk, score in vec_results:
        if id(chunk) in seen:
            seen[id(chunk)] = (chunk, seen[id(chunk)][1] + score * 0.4)
        else:
            seen[id(chunk)] = (chunk, score * 0.4)
    
    sorted_r = sorted(seen.values(), key=lambda x: x[1], reverse=True)
    return sorted_r[:top_k]


def _apply_parent_document(chunks: List[Tuple[DocumentChunk, float]]) -> List[Tuple[DocumentChunk, float]]:
    """ParentDocument：命中子块，替换为父块内容"""
    results = []
    for chunk, score in chunks:
        if chunk.parent_text and len(chunk.parent_text) > len(chunk.text) * 1.5:
            parent_chunk = DocumentChunk(
                text=chunk.parent_text,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                heading_chain=chunk.heading_chain,
                doc_type=chunk.doc_type,
                parent_text=chunk.parent_text,
            )
            results.append((parent_chunk, score))
        else:
            results.append((chunk, score))
    
    # 去重
    deduped = []
    seen = set()
    for chunk, score in results:
        key = chunk.text[:200]
        if key not in seen:
            seen.add(key)
            deduped.append((chunk, score))
    return deduped


def _rerank_with_metadata(query_analysis: Dict[str, Any], candidates: List[Tuple[DocumentChunk, float]]) -> List[Tuple[DocumentChunk, float]]:
    """
    基于metadata的重排序
    根据问题类型、意图和实体匹配进行二次排序
    """
    query_question_type = query_analysis['question_type']
    query_intent = query_analysis['intent']
    query_entities = query_analysis['entities']
    
    scored = []
    for chunk, base_score in candidates:
        score = base_score
        
        # 问题类型匹配加分
        if query_question_type in chunk.question_types:
            score += 0.1
        
        # 意图匹配加分
        if query_intent == 'setup':
            if '操作指南' in chunk.semantic_tags or '设备维护' in chunk.semantic_tags:
                score += 0.08
        elif query_intent == 'troubleshoot':
            if '故障排除' in chunk.semantic_tags:
                score += 0.08
        elif query_intent == 'calculation':
            if '技术计算' in chunk.semantic_tags:
                score += 0.08
        elif query_intent == 'information':
            if '概念说明' in chunk.semantic_tags:
                score += 0.08
        
        # 实体匹配加分
        for entity_type, values in query_entities.items():
            if entity_type in chunk.entities:
                matches = set(values) & set(chunk.entities[entity_type])
                if matches:
                    score += len(matches) * 0.03
        
        scored.append((chunk, min(score, 1.0)))
    
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _format_results(results: List[Tuple[DocumentChunk, float]], top_k: int) -> str:
    """格式化为带来源标记和置信度的文本"""
    formatted = []
    sources = set()
    
    for i, (chunk, score) in enumerate(results[:top_k]):
        source_tag = f"[来源:{i+1}]"
        if score >= 0.7:
            confidence_icon = "✅"
        elif score >= 0.4:
            confidence_icon = "⚠️"
        else:
            confidence_icon = "🔍"
        
        formatted.append(
            f"{source_tag} {confidence_icon} {chunk.section_path} (置信度: {score:.2f})\n"
            f"{chunk.text}\n"
        )
        sources.add(chunk.source)
    
    context = "\n---\n".join(formatted)
    return context


def _build_sources_metadata(results: List[Tuple[DocumentChunk, float]], top_k: int) -> list[dict]:
    """从检索结果中提取结构化来源元数据，供 Agent 回答后追加引用"""
    sources_meta = []
    seen = set()
    for i, (chunk, score) in enumerate(results[:top_k]):
        src = chunk.source or "未知文档"
        section = chunk.section_path or (" > ".join(chunk.heading_chain) if chunk.heading_chain else "")
        
        # 同文档同章节去重（保留最高分）
        dedup_key = f"{src}::{section}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        
        sources_meta.append({
            "id": i + 1,
            "source": src,
            "section": section,
            "score": round(score, 4),
            "tags": list(chunk.semantic_tags)[:3] if chunk.semantic_tags else [],
        })
    return sources_meta


# ── 主类 ──

class OrthopedicRAG:
    def __init__(self, docs_dir: str = DOCS_DIR, rebuild: bool = False):
        self.docs_dir = docs_dir
        self.chunks: List[DocumentChunk] = []
        self.query_analyzer = QueryAnalyzer()
        self._init(rebuild)
    
    # ── 文件 hash 追踪（增量更新） ──

    def _compute_file_hashes(self) -> dict[str, str]:
        """扫描 docs 目录，计算每个文件的内容 hash"""
        hashes = {}
        if not os.path.exists(self.docs_dir):
            return hashes
        for fname in os.listdir(self.docs_dir):
            fpath = os.path.join(self.docs_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "rb") as f:
                        hashes[fname] = hashlib.md5(f.read()).hexdigest()
                except Exception:
                    hashes[fname] = ""
        return hashes

    def _load_file_hashes(self) -> dict[str, str]:
        """从磁盘加载上一次的 hash 记录"""
        if not os.path.exists(FILE_HASH_PATH):
            return {}
        try:
            import json
            with open(FILE_HASH_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_file_hashes(self, hashes: dict[str, str]):
        """将当前 hash 记录持久化到磁盘"""
        os.makedirs(os.path.dirname(FILE_HASH_PATH), exist_ok=True)
        try:
            import json
            with open(FILE_HASH_PATH, "w") as f:
                json.dump(hashes, f, indent=2)
        except Exception as e:
            log("WARN", "persist", f"hash 保存失败: {get_error_summary(e)}")

    def _has_docs_changed(self) -> bool:
        """检查 docs 目录是否有新增/修改/删除的文档（快速比对 hash）"""
        old_hashes = self._load_file_hashes()
        new_hashes = self._compute_file_hashes()
        return old_hashes != new_hashes

    def _init(self, rebuild: bool = False):
        # 智能检测：如果缓存存在且文档未变化，直接加载缓存
        if not rebuild:
            cache_exists = os.path.exists(CHUNKS_CACHE_PATH)
            docs_changed = self._has_docs_changed()
            if cache_exists and not docs_changed:
                if self._load_cache():
                    print(f"骨科知识库加载完成（缓存），共 {len(self.chunks)} 个文档片段")
                    return
                else:
                    log("WARN", "persist", "缓存加载失败，重新构建")
        
        print(f"正在加载文档目录: {self.docs_dir}")
        if not os.path.exists(self.docs_dir):
            os.makedirs(self.docs_dir, exist_ok=True)
        
        try:
            self.chunks = load_directory(self.docs_dir, max_chars=MAX_CHARS_PER_CHUNK)
            print(f"共加载 {len(self.chunks)} 个文档片段")
            degradation.record_success("docs_loader")
        except Exception as e:
            log("ERROR", "docs_loader", f"文档加载失败: {get_error_summary(e)}")
            degradation.record_failure("docs_loader")
            self.chunks = []
            return
        
        # 打印统计信息
        if self.chunks:
            total_keywords = sum(len(c.keywords) for c in self.chunks)
            total_entities = sum(len(c.entities) for c in self.chunks)
            avg_priority = sum(c.priority_score for c in self.chunks) / len(self.chunks)
            print(f"  关键词总数: {total_keywords}, 实体总数: {total_entities}")
            print(f"  平均优先级: {avg_priority:.2f}")
        
        if not self.chunks:
            return
        
        _build_vector_db(self.chunks)
        self._save_cache()
        
        # 构建索引后保存文件 hash，下次启动做增量检测
        new_hashes = self._compute_file_hashes()
        self._save_file_hashes(new_hashes)
        log("INFO", "persist", f"文件 hash 已保存（{len(new_hashes)} 个文件）")
    
    def search_with_sources(self, query: str, top_k: int = FINAL_TOP_K) -> dict:
        """
        检索并返回 (formatted_context, sources_metadata)。
        
        返回:
            {
                "context": "带 [来源:N] 标记的文本 → 喂给 LLM",
                "sources_metadata": [  → 用于在回答后追加引用块
                    {"id":1, "source":"xxx.md", "section":"章节名", "score":0.89},
                    ...
                ]
            }
        检索失败时返回 {"context": "", "sources_metadata": []}
        """
        if not self.chunks:
            return {"context": "", "sources_metadata": []}
        
        # 查询缓存
        cache_key = f"sources:{query}_{top_k}"
        cached = _query_cache.get(cache_key)
        if cached:
            return json.loads(cached)
        
        t0 = time.time()
        
        # Step 1: 分析查询
        query_analysis = self.query_analyzer.analyze(query)
        print(f"  查询分析: 关键词={query_analysis['keywords']}, 实体={query_analysis['entities']}, "
              f"问题类型={query_analysis['question_type']}, 意图={query_analysis['intent']}")
        
        # Step 2-4: 多路召回 + ParentDocument + metadata 重排序
        candidates = _hybrid_search(self.chunks, query, query_analysis, top_k=HYBRID_TOP_K)
        if not candidates:
            return {"context": "", "sources_metadata": []}
        parent_candidates = _apply_parent_document(candidates)
        reranked = _rerank_with_metadata(query_analysis, parent_candidates)
        
        # Step 5: Cross-encoder 精排
        cross_result = _rerank_with_cross_encoder(query, reranked[:RERANK_TOP_K], top_k=RERANK_TOP_K)
        if cross_result is not None:
            print(f"  ✅ Cross-encoder 精排完成，最高分: {cross_result[0][1]:.4f}")
            reranked = cross_result
        
        # Step 6: 格式化
        context = _format_results(reranked, top_k)
        sources_metadata = _build_sources_metadata(reranked, top_k)
        
        elapsed = time.time() - t0
        print(f"  检索完成，耗时 {elapsed:.2f}s，共 {len(sources_metadata)} 个来源")
        
        # 缓存结果
        _query_cache.set(cache_key, json.dumps({"context": context, "sources_metadata": sources_metadata}, ensure_ascii=False))
        
        return {"context": context, "sources_metadata": sources_metadata}
    
    def search(self, query: str, top_k: int = FINAL_TOP_K) -> str:
        if not self.chunks:
            return ""
        
        # 查询缓存
        cache_key = f"{query}_{top_k}"
        cached = _query_cache.get(cache_key)
        if cached:
            return cached
        
        # Step 1: 分析查询
        query_analysis = self.query_analyzer.analyze(query)
        print(f"  查询分析: 关键词={query_analysis['keywords']}, 实体={query_analysis['entities']}, "
              f"问题类型={query_analysis['question_type']}, 意图={query_analysis['intent']}, "
              f"置信度={query_analysis['confidence']:.2f}")
        
        # Step 2: 混合检索
        candidates = _hybrid_search(self.chunks, query, query_analysis, top_k=HYBRID_TOP_K)
        if not candidates:
            return ""
        
        # Step 3: ParentDocument
        parent_candidates = _apply_parent_document(candidates)
        
        # Step 4: 基于metadata的重排序
        reranked = _rerank_with_metadata(query_analysis, parent_candidates)
        
        # Step 5: Cross-encoder 精排
        #   - 用 BERT 级模型对 (query, doc) 对逐一打分，替代粗排分数
        #   - 分数更精准，但速度较慢（约 0.5 秒 / 对）
        #   - 加载失败时返回 None，自动降级为 metadata 重排序结果
        cross_result = _rerank_with_cross_encoder(query, reranked[:RERANK_TOP_K], top_k=RERANK_TOP_K)
        if cross_result is not None:
            print(f"  ✅ Cross-encoder 精排完成，最高分: {cross_result[0][1]:.4f}")
            reranked = cross_result
        
        # Step 6: 取最终结果并格式化
        result = _format_results(reranked, top_k)
        
        # 缓存结果
        _query_cache.set(cache_key, result)
        
        return result
    
    def search_with_analysis(self, query: str, top_k: int = FINAL_TOP_K) -> Dict[str, Any]:
        """返回包含检索分析信息的完整结果"""
        if not self.chunks:
            return {"context": "", "analysis": {}, "candidates": []}
        
        query_analysis = self.query_analyzer.analyze(query)
        
        candidates = _hybrid_search(self.chunks, query, query_analysis, top_k=HYBRID_TOP_K)
        parent_candidates = _apply_parent_document(candidates)
        reranked = _rerank_with_metadata(query_analysis, parent_candidates)
        
        result = {
            "query": query,
            "analysis": query_analysis,
            "context": _format_results(reranked, top_k),
            "candidates": [
                {
                    "section_path": c.section_path,
                    "source": c.source,
                    "score": score,
                    "keywords": c.keywords,
                    "entities": c.entities,
                    "semantic_tags": list(c.semantic_tags),
                }
                for c, score in reranked[:top_k]
            ],
        }
        
        return result
    
    def _load_cache(self) -> bool:
        if not os.path.exists(CHUNKS_CACHE_PATH):
            return False
        try:
            with open(CHUNKS_CACHE_PATH, "rb") as f:
                self.chunks = pickle.load(f)
            log("INFO", "cache", "缓存加载成功")
            return True
        except (pickle.UnpicklingError, EOFError, Exception) as e:
            log("WARN", "cache", f"缓存文件损坏，将重建: {get_error_summary(e)}")
            # 删除损坏的缓存文件
            try:
                os.remove(CHUNKS_CACHE_PATH)
            except OSError:
                pass
            return False
    
    def _save_cache(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        try:
            with open(CHUNKS_CACHE_PATH, "wb") as f:
                pickle.dump(self.chunks, f)
            print(f"文档缓存已保存（{len(self.chunks)} 个片段）")
        except Exception as e:
            print(f"  缓存保存失败: {e}")


_rag_instance = None

def get_rag(rebuild: bool = False) -> OrthopedicRAG:
    global _rag_instance
    if _rag_instance is None or rebuild:
        _rag_instance = OrthopedicRAG(rebuild=rebuild)
    return _rag_instance


if __name__ == "__main__":
    print("=" * 70)
    print("骨科导航 RAG v4 - 增强版检索测试")
    print("=" * 70)
    rag = get_rag(rebuild=True)
    
    test_queries = [
        "髋中心是怎么计算的？",
        "NDI相机怎么连接？",
        "下肢力线怎么计算？",
        "DICOM文件怎么导入？",
        "如何校准导航系统？",
        "导航系统定位精度是多少？",
    ]
    
    for q in test_queries:
        print(f"\n{'='*70}")
        print(f"查询: {q}")
        print("-" * 70)
        t0 = time.time()
        r = rag.search(q, top_k=3)
        elapsed = time.time() - t0
        print(f"检索耗时: {elapsed:.2f}s")
        print(r[:500] if r else "(无结果)")