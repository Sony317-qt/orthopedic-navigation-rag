"""
文档加载器 v3 - 增强版语义分块策略
支持 MD/PDF/PPTX/TXT，特性：
  - 保留标题层级链（L1 > L2 > L3）
  - 智能分割：按标题边界分割，不截断段落
  - 智能合并：小章节自动合并，防止碎片化
  - 来源追溯：记录每个片段的完整标题路径
  - 智能metadata提取：关键词、实体、语义标签
"""
import os
import re
from typing import List, Optional, Dict, Set, Any

# 中文/英文段落分隔符
PARAGRAPH_BOUNDARY = re.compile(r'(\n\s*\n|\r\n\s*\r\n)')
# 列表项
LIST_ITEM = re.compile(r'^(\s*[-*•]|\s*\d+[.、])', re.MULTILINE)
# 中英文句号、问号、感叹号
SENTENCE_BOUNDARY = re.compile(r'([。！？.!?]\s*)')

#PARAGRAPH_BOUNDARY 是为了按 空行 把文本拆成 段落
# 列表项 是为了按 列表项 把文本拆成 列表项
# 中英文句号、问号、感叹号 是为了按 句号、问号、感叹号 把文本拆成 句子

# 技术领域关键词模式
TECH_KEYWORDS_PATTERNS = [
    # 设备名称
    re.compile(r'(NDI|光学导航|追踪系统|定位系统|导航定位)'),
    re.compile(r'(相机|传感器|探针|标记点|反光球)'),
    re.compile(r'(手术器械|导航器械|手术工具)'),
    
    # 技术术语
    re.compile(r'(髋中心|股骨中心|胫骨中心|旋转中心)'),
    re.compile(r'(力线|下肢力线|机械轴|解剖轴)'),
    re.compile(r'(DICOM|STL|CT|MRI|影像)'),
    re.compile(r'(配准|标定|校准|注册)'),
    re.compile(r'(坐标系|参考系|定位精度)'),
    re.compile(r'(实时追踪|导航精度|误差分析)'),
    
    # 操作步骤
    re.compile(r'(连接|配置|安装|调试|校准)'),
    re.compile(r'(导入|导出|保存|加载)'),
    re.compile(r'(计算|测量|定位|追踪)'),
    
    # 问题类型关键词
    re.compile(r'(如何|怎么|怎样|方法|步骤)'),
    re.compile(r'(问题|故障|错误|异常|失败)'),
    re.compile(r'(原理|机制|概念|定义)'),
    re.compile(r'(配置|参数|设置|选项)'),
]

# 实体类型定义
ENTITY_TYPES = {
    '设备': ['相机', '传感器', '探针', '标记点', '器械', '系统'],
    '部位': ['髋', '股骨', '胫骨', '膝关节', '下肢'],
    '技术': ['配准', '标定', '追踪', '导航', '定位'],
    '文件': ['DICOM', 'STL', 'CT', 'MRI'],
    '操作': ['连接', '配置', '安装', '计算', '测量'],
}


class DocumentChunk:
    """文档片段，包含文本内容和完整的来源追溯信息 + 增强metadata"""
    
    def __init__(
        self,
        text: str,
        source: str,
        chunk_index: int = 0,
        heading_chain: Optional[List[str]] = None,
        doc_type: str = "",
        parent_text: str = "",
    ):
        self.text = text  # 文本内容
        self.source = source                  # 文件名
        self.heading_chain = heading_chain or []  # 标题层级链
        self.chunk_index = chunk_index
        self.doc_type = doc_type
        self.char_count = len(text)
        self.parent_text = parent_text  # 父块全文（章节级）
        
        # 增强metadata字段
        self.keywords: List[str] = []           # 提取的关键词 偏技术
        self.entities: Dict[str, List[str]] = {}  # 识别的实体 {'设备': [...], '部位': [...]} 偏类型
        self.semantic_tags: Set[str] = set()    # 语义标签  偏总结
        self.priority_score: float = 0.0        # 优先级分数
        self.question_types: Set[str] = set()   # 匹配的问题类型
        
        # 自动提取metadata
        self._extract_metadata()
    
    @property # 方法当属性使用，使用的时候不加（）
    def heading(self) -> str:
        """获取最具体的标题（最后一层）"""
        return self.heading_chain[-1] if self.heading_chain else ""
    
    @property
    def section_path(self) -> str:
        """获取完整的章节路径，如 '文档名 > 架构设计 > 相机模块'"""
        return " > ".join(self.heading_chain) if self.heading_chain else self.source
    
    def _extract_metadata(self):
        """自动提取文档片段的metadata"""
        text_lower = self.text.lower()
        
        # 1. 提取关键词
        self.keywords = self._extract_keywords(text_lower)
        
        # 2. 识别实体
        self.entities = self._extract_entities(text_lower)
        
        # 3. 识别语义标签
        self.semantic_tags = self._extract_semantic_tags(text_lower)
        
        # 4. 识别问题类型
        self.question_types = self._extract_question_types(text_lower)
        
        # 5. 计算优先级分数
        self.priority_score = self._calculate_priority()
    
    def _extract_keywords(self, text: str) -> List[str]:
        """从文本中提取技术关键词"""
        keywords = set()
        
        # 匹配预定义的技术关键词模式
        for pattern in TECH_KEYWORDS_PATTERNS:
            matches = pattern.findall(text)
            keywords.update([m.strip() for m in matches if m.strip()])
        
        # 从标题链中提取关键词
        for heading in self.heading_chain:
            heading_lower = heading.lower()
            for pattern in TECH_KEYWORDS_PATTERNS:
                matches = pattern.findall(heading_lower)
                keywords.update([m.strip() for m in matches if m.strip()])
        
        return sorted(list(keywords))
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """识别文本中的实体"""
        entities = {}
        
        for entity_type, keywords in ENTITY_TYPES.items():
            found = []
            for keyword in keywords:
                if keyword in text:
                    found.append(keyword)
            if found:
                entities[entity_type] = found
        
        return entities
    
    def _extract_semantic_tags(self, text: str) -> Set[str]:
        """识别语义标签"""
        tags = set()
        
        # 根据内容类型添加标签
        if any(p in text for p in ['步骤', '方法', '操作', '流程']):
            tags.add('操作指南')
        
        if any(p in text for p in ['原理', '机制', '概念', '定义', '介绍']):
            tags.add('概念说明')
        
        if any(p in text for p in ['问题', '故障', '错误', '异常', '解决']):
            tags.add('故障排除')
        
        if any(p in text for p in ['配置', '参数', '设置', '选项']):
            tags.add('配置说明')
        
        if any(p in text for p in ['计算', '公式', '算法', '精度']):
            tags.add('技术计算')
        
        if any(p in text for p in ['连接', '安装', '调试', '校准']):
            tags.add('设备维护')
        
        # 根据文档类型添加标签
        if self.doc_type == '.pdf':
            tags.add('技术文档')
        elif self.doc_type == '.pptx':
            tags.add('演示文稿')
        elif self.doc_type == '.md':
            tags.add('设计文档')
        
        return tags
    
    def _extract_question_types(self, text: str) -> Set[str]:
        """识别该文档可以回答的问题类型"""
        question_types = set()
        
        if any(p in text for p in ['如何', '怎么', '怎样', '步骤']):
            question_types.add('how')
        
        if any(p in text for p in ['什么', '定义', '概念', '是什么']):
            question_types.add('what')
        
        if any(p in text for p in ['为什么', '原因', '原理']):
            question_types.add('why')
        
        if any(p in text for p in ['哪里', '位置', '如何找到']):
            question_types.add('where')
        
        if any(p in text for p in ['配置', '参数', '设置']):
            question_types.add('configure')
        
        if any(p in text for p in ['问题', '错误', '故障', '异常']):
            question_types.add('troubleshoot')
        
        return question_types
    
    def _calculate_priority(self) -> float:
        """计算优先级分数（用于排序）"""
        score = 0.0
        
        # 基于关键词数量
        score += min(len(self.keywords) * 0.1, 0.3)
        
        # 基于实体数量
        score += min(len(self.entities) * 0.1, 0.2)
        
        # 基于标题深度
        score += min(len(self.heading_chain) * 0.05, 0.2)
        
        # 基于文本长度（适中最好）
        if 500 <= self.char_count <= 2000:
            score += 0.2
        elif 300 <= self.char_count < 500:
            score += 0.1
        
        # 基于文档类型优先级
        priority_types = {'.md': 0.1, '.pdf': 0.05, '.pptx': 0.03, '.txt': 0}
        score += priority_types.get(self.doc_type, 0)
        
        return min(score, 1.0)
    
    def matches_query(self, query_keywords: Set[str], query_entities: Dict[str, List[str]]) -> bool:
        """判断是否匹配查询的关键词和实体"""
        # 检查关键词匹配
        chunk_keywords_set = set(self.keywords)
        if chunk_keywords_set & query_keywords:
            return True
        
        # 检查实体匹配
        for entity_type, values in query_entities.items():
            if entity_type in self.entities:
                if set(values) & set(self.entities[entity_type]):
                    return True
        
        return False
    
    def __repr__(self):  # 定义对象的可读字符串表示，方便打印
        return (f"DocumentChunk("
                f"source={self.source}, "
                f"path={self.section_path}, "
                f"chars={self.char_count}, "
                f"keywords={len(self.keywords)}, "
                f"priority={self.priority_score:.2f})")

# ── 通用工具 ─────────────────────────────────────────────────

def _split_paragraphs(text: str) -> List[str]:
    """按空行分割段落"""
    parts = PARAGRAPH_BOUNDARY.split(text)
    paras = []
    buf = ""
    for part in parts:
        if re.match(r'^\s*$', part):
            if buf.strip():
                paras.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        paras.append(buf.strip())
    return paras


def _split_sentences(text: str) -> List[str]:
    """按句号分割句子"""
    parts = SENTENCE_BOUNDARY.split(text)
    sents = []
    buf = ""
    for part in parts:
        if re.match(r'^[。！？.!?]\s*$', part):
            buf += part
        else:
            if buf:
                buf += part
            else:
                buf = part
    if buf.strip():
        sents.append(buf.strip())
    return sents if sents else [text]


def _calc_headinglevel(line: str) -> int:
    """计算 Markdown 标题级别，不是标题返回 0"""
    m = re.match(r'^(#{1,6})\s', line)
    return len(m.group(1)) if m else 0


def _is_heading(line: str, min_level: int = 1) -> bool:
    """判断是否为 Markdown 标题"""
    return _calc_headinglevel(line) >= min_level


def _extract_heading_text(line: str) -> str:
    """提取标题文字"""
    m = re.match(r'^#{1,6}\s+(.+)$', line)
    return m.group(1).strip() if m else line.strip()


def _merge_small_chunks(chunks: List[DocumentChunk], min_chars: int = 300) -> List[DocumentChunk]:
    """合并过小的相邻片段"""
    if not chunks:
        return chunks
    
    merged = []
    for chunk in chunks:
        if merged and chunk.char_count < min_chars:
            prev = merged[-1]
            if prev.doc_type == chunk.doc_type:  # 合并相同类型的片段
                prev.text += "\n\n" + chunk.text
                prev.char_count = len(prev.text)
                if chunk.heading_chain and not prev.heading_chain:  # 合并标题
                    prev.heading_chain = chunk.heading_chain
                if len(chunk.parent_text) > len(prev.parent_text):  # 合并父文本
                    prev.parent_text = chunk.parent_text
                # 合并metadata
                prev.keywords = list(set(prev.keywords + chunk.keywords))
                for entity_type, values in chunk.entities.items():
                    prev.entities[entity_type] = list(set(prev.entities.get(entity_type, []) + values))
                prev.semantic_tags.update(chunk.semantic_tags)
                prev.question_types.update(chunk.question_types)
                prev.priority_score = (prev.priority_score + chunk.priority_score) / 2
                continue
        merged.append(chunk)
    
    if len(merged) >= 2 and merged[-1].char_count < min_chars:  # 合并最后一个片段
        last = merged.pop()
        prev = merged[-1]
        if prev.doc_type == last.doc_type:
            prev.text += "\n\n" + last.text
            prev.char_count = len(prev.text)
    
    for i, chunk in enumerate(merged):
        chunk.chunk_index = i
    
    return merged


# ── Markdown 解析 ──────────────────────────────────────────────

def load_md(filepath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """语义加载 Markdown 文件"""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    
    filename = os.path.basename(filepath)
    doc_title = os.path.splitext(filename)[0]
    h1_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if h1_match:
        doc_title = h1_match.group(1).strip()
    
    split_pattern = re.compile(r'^(#{1,2})\s+', re.MULTILINE)
    splits = [(m.start(), m.group()) for m in split_pattern.finditer(content)]
    splits.append((len(content), ""))
    
    top_sections = []
    for i in range(len(splits) - 1):
        start, _ = splits[i]
        end = splits[i + 1][0]
        sec = content[start:end].strip()
        if sec:
            top_sections.append(sec)
    
    raw_chunks = []
    heading_chain_stack = [doc_title]
    
    for sec_idx, section in enumerate(top_sections):
        chunk_idx_base = len(raw_chunks)
        
        first_line = section.split('\n')[0]
        hl = _calc_headinglevel(first_line)
        sec_title = _extract_heading_text(first_line) if hl >= 1 else ""
        
        if hl == 1:
            heading_chain_stack = [sec_title]
        elif hl == 2:
            if len(heading_chain_stack) >= 2:
                heading_chain_stack = heading_chain_stack[:1] + [sec_title]
            else:
                heading_chain_stack.append(sec_title)
        
        if len(section) <= max_chars:
            raw_chunks.append(DocumentChunk(
                text=section,
                source=filename,
                chunk_index=chunk_idx_base,
                heading_chain=list(heading_chain_stack),
                doc_type=".md",
                parent_text=section,
            ))
        else:
            sub_sections = _split_md_subsections(section, max_chars, heading_chain_stack, parent_section=section)
            for sub in sub_sections:
                sub.chunk_index = chunk_idx_base + len(raw_chunks)
                raw_chunks.append(sub)
    
    chunks = _merge_small_chunks(raw_chunks)
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i
    
    return chunks


def _split_md_subsections(
    section: str, max_chars: int, parent_chain: List[str], parent_section: str = ""
) -> List[DocumentChunk]:
    """递归分割 Markdown 大章节"""
    sub_pattern = re.compile(r'^(#{3,4})\s+', re.MULTILINE)
    splits = [(m.start(), m.group()) for m in sub_pattern.finditer(section)]
    
    if not splits:
        return _split_by_paragraphs(section, max_chars, parent_chain, parent_section)
    
    splits.append((len(section), ""))
    
    chunks = []
    chain = list(parent_chain)
    
    for i in range(len(splits) - 1):
        start, _ = splits[i]
        end = splits[i + 1][0]
        sub_sec = section[start:end].strip()
        if not sub_sec:
            continue
        
        first_line = sub_sec.split('\n')[0]
        hl = _calc_headinglevel(first_line)
        sub_title = _extract_heading_text(first_line) if hl >= 3 else ""
        
        sub_chain = list(chain)
        if sub_title:
            sub_chain.append(sub_title)
        
        if len(sub_sec) <= max_chars:
            chunks.append(DocumentChunk(
                text=sub_sec,
                source="",
                chunk_index=0,
                heading_chain=sub_chain,
                doc_type=".md",
                parent_text=parent_section or section,
            ))
        else:
            para_chunks = _split_by_paragraphs(sub_sec, max_chars, sub_chain, parent_section or section)
            chunks.extend(para_chunks)
    
    return chunks


def _split_by_paragraphs(
    text: str, max_chars: int, heading_chain: List[str], parent_section: str = ""
) -> List[DocumentChunk]:
    """按段落边界分割过长的文本"""
    paras = _split_paragraphs(text)
    
    chunks = []
    buffer = ""
    buf_chain = list(heading_chain)
    
    for para in paras:
        if not para.strip():
            continue
        if len(buffer) + len(para) > max_chars and buffer:
            chunks.append(DocumentChunk(
                text=buffer.strip(),
                source="",
                chunk_index=0,
                heading_chain=buf_chain,
                doc_type=".md",
                parent_text=parent_section or text,
            ))
            buffer = para
        else:
            buffer = (buffer + "\n\n" + para) if buffer else para
    
    if buffer.strip():
        chunks.append(DocumentChunk(
            text=buffer.strip(),
            source="",
            chunk_index=0,
            heading_chain=buf_chain,
            doc_type=".md",
            parent_text=parent_section or text,
        ))
    
    if not chunks:
        chunks.append(DocumentChunk(
            text=text.strip(),
            source="",
            chunk_index=0,
            heading_chain=heading_chain,
            doc_type=".md",
            parent_text=parent_section or text,
        ))
    
    return chunks


# ── PDF 解析 ──────────────────────────────────────────────────

PDF_HEADING_PATTERNS = [
    re.compile(r'^#{1,6}\s+\S+'),
    re.compile(r'^第[一二三四五六七八九十百]+[章节篇]\s+\S+'),
    re.compile(r'^\d+\.\d+\s+\S+'),
    re.compile(r'^\d+\.\s+\S+'),
    re.compile(r'^[A-Z][A-Z\s]{3,}$'),
]


def _is_pdf_heading(line: str) -> bool:
    """判断 PDF 中的一行是否为章节标题"""
    line_stripped = line.strip()
    if not line_stripped or len(line_stripped) > 100:
        return False
    for pattern in PDF_HEADING_PATTERNS:
        if pattern.search(line_stripped):
            return True
    return False


def load_pdf(filepath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """语义加载 PDF 文件"""
    from pypdf import PdfReader
    
    filename = os.path.basename(filepath)
    doc_title = os.path.splitext(filename)[0]
    
    raw_chunks = []
    
    try:
        reader = PdfReader(filepath)
        page_texts = []
        for page in reader.pages:
            text = (page.extract_text() or "").strip()
            page_texts.append(text)
        
        merged_pages = _merge_small_pages(page_texts, min_chars=200)
        
        for page_idx, (page_nums, text) in enumerate(merged_pages):
            if not text:
                continue
            
            page_label = f"第 {page_nums[0]+1}~{page_nums[-1]+1} 页" if len(page_nums) > 1 else f"第 {page_nums[0]+1} 页"
            
            lines = text.split('\n')
            detected_headings = []
            for line in lines:
                if _is_pdf_heading(line):
                    detected_headings.append(line.strip())
            
            chain = [doc_title, page_label]
            if detected_headings:
                chain.append(detected_headings[0][:60])
            
            if len(text) <= max_chars:
                raw_chunks.append(DocumentChunk(
                    text=text,
                    source=filename,
                    chunk_index=0,
                    heading_chain=chain,
                    doc_type=".pdf",
                ))
            else:
                paras = _split_paragraphs(text)
                buffer = ""
                for para in paras:
                    if len(buffer) + len(para) > max_chars and buffer:
                        raw_chunks.append(DocumentChunk(
                            text=buffer.strip(),
                            source=filename,
                            chunk_index=0,
                            heading_chain=chain,
                            doc_type=".pdf",
                        ))
                        buffer = para
                    else:
                        buffer = (buffer + "\n\n" + para) if buffer else para
                if buffer.strip():
                    raw_chunks.append(DocumentChunk(
                        text=buffer.strip(),
                        source=filename,
                        chunk_index=0,
                        heading_chain=chain,
                        doc_type=".pdf",
                    ))
    
    except Exception as e:
        raw_chunks.append(DocumentChunk(
            text=f"[PDF 解析错误] {str(e)}",
            source=filename,
            chunk_index=0,
            heading_chain=[doc_title],
            doc_type=".pdf",
        ))
    
    chunks = _merge_small_chunks(raw_chunks)
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i
    
    return chunks


def _merge_small_pages(pages: List[str], min_chars: int = 200) -> List[tuple]:
    """合并相邻的短页面"""
    if not pages:
        return []
    
    merged = []
    buffer_text = ""
    buffer_indices = []
    
    for i, text in enumerate(pages):
        if not text.strip():
            continue
        if len(buffer_text) < min_chars:
            buffer_text = (buffer_text + "\n\n" + text) if buffer_text else text
            buffer_indices.append(i)
        else:
            merged.append((buffer_indices, buffer_text))
            buffer_text = text
            buffer_indices = [i]
    
    if buffer_text.strip():
        merged.append((buffer_indices, buffer_text))
    
    return merged


# ── PPTX 解析 ──────────────────────────────────────────────────

def load_pptx(filepath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """语义加载 PPTX 文件"""
    from pptx import Presentation
    
    filename = os.path.basename(filepath)
    doc_title = os.path.splitext(filename)[0]
    
    slide_chunks = []
    
    try:
        prs = Presentation(filepath)
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_texts = []
            slide_title = ""
            
            for shape in slide.shapes:
                if not hasattr(shape, "text"):
                    continue
                text = shape.text.strip()
                if not text:
                    continue
                
                if shape == slide.shapes.title:
                    slide_title = text
                else:
                    slide_texts.append(text)
            
            if not slide_title and not slide_texts:
                continue
            
            title = slide_title or f"幻灯片 {slide_num}"
            
            if slide_texts:
                content = slide_title + "\n\n" + "\n".join(slide_texts) if slide_title else "\n".join(slide_texts)
            else:
                content = slide_title
            
            slide_chunks.append(DocumentChunk(
                text=content,
                source=filename,
                chunk_index=slide_num - 1,
                heading_chain=[doc_title, f"幻灯片 {slide_num}", title],
                doc_type=".pptx",
            ))
    
    except Exception as e:
        slide_chunks.append(DocumentChunk(
            text=f"[PPTX 解析错误] {str(e)}",
            source=filename,
            chunk_index=0,
            heading_chain=[doc_title],
            doc_type=".pptx",
        ))
    
    merged = _merge_small_chunks(slide_chunks, min_chars=100)
    for i, chunk in enumerate(merged):
        chunk.chunk_index = i
    
    return merged


# ── TXT 解析 ──────────────────────────────────────────────────

def load_txt(filepath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """语义加载 TXT 文件"""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    
    filename = os.path.basename(filepath)
    doc_title = os.path.splitext(filename)[0]
    
    paragraphs = [p.strip() for p in _split_paragraphs(content) if p.strip()]
    if not paragraphs:
        return []
    
    chunks = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) > max_chars and buffer:
            chunks.append(DocumentChunk(
                text=buffer.strip(),
                source=filename,
                chunk_index=0,
                heading_chain=[doc_title],
                doc_type=".txt",
            ))
            buffer = para
        else:
            buffer = (buffer + "\n\n" + para) if buffer else para
    
    if buffer.strip():
        chunks.append(DocumentChunk(
            text=buffer.strip(),
            source=filename,
            chunk_index=0,
            heading_chain=[doc_title],
            doc_type=".txt",
        ))
    
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i
    
    return chunks


# ── 统一入口 ──────────────────────────────────────────────────

def load_document(filepath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """自动识别文件类型并加载文档（智能分块）"""
    ext = os.path.splitext(filepath)[1].lower()
    
    loaders = {
        ".md": load_md,        # Markdown → 按标题层级切分
        ".pdf": load_pdf,      # PDF → 按段落和句子切分
        ".pptx": load_pptx,    # PPTX → 按幻灯片切分
        ".txt": load_txt,      # 纯文本 → 按段落切分
    }
    
    loader = loaders.get(ext)
    if loader:
        return loader(filepath, max_chars)  # 调用对应的加载器
    else:
        filename = os.path.basename(filepath)
        return [DocumentChunk(
            text=f"[不支持的文档格式: {ext}]",
            source=filename,
            chunk_index=0,
            doc_type=ext,
        )]


def load_directory(dirpath: str, max_chars: int = 2000) -> List[DocumentChunk]:
    """加载目录下所有支持的文档"""
    supported_exts = {".md", ".pdf", ".pptx", ".txt"}
    all_chunks = []
    
    if not os.path.exists(dirpath):
        print(f"目录不存在: {dirpath}")
        return all_chunks
    
    for filename in sorted(os.listdir(dirpath)):
        filepath = os.path.join(dirpath, filename)
        ext = os.path.splitext(filename)[1].lower()
        
        if os.path.isfile(filepath) and ext in supported_exts:
            print(f"  加载: {filename}")
            chunks = load_document(filepath, max_chars)
            all_chunks.extend(chunks)
            print(f"    → {len(chunks)} 个片段")
    
    return all_chunks


# ── 查询分析器 ──────────────────────────────────────────────────

class QueryAnalyzer:
    """查询分析器 - 分析用户查询并提取关键词、实体和问题类型"""
    
    def __init__(self):
        pass
    
    def analyze(self, query: str) -> Dict[str, Any]:
        """分析查询，提取语义信息"""
        query_lower = query.lower()
        
        result = {
            'query': query,
            'keywords': [],
            'entities': {},
            'question_type': None,
            'intent': '',
            'confidence': 0.0,
        }
        
        # 1. 提取关键词
        result['keywords'] = self._extract_query_keywords(query_lower)
        
        # 2. 识别实体
        result['entities'] = self._extract_query_entities(query_lower)
        
        # 3. 判断问题类型
        result['question_type'] = self._detect_question_type(query_lower)
        
        # 4. 识别意图
        result['intent'] = self._detect_intent(query_lower)
        
        # 5. 计算置信度
        result['confidence'] = self._calculate_confidence(result)
        
        return result
    
    def _extract_query_keywords(self, query: str) -> List[str]:
        """从查询中提取关键词"""
        keywords = set()
        
        # 匹配预定义的技术关键词模式
        for pattern in TECH_KEYWORDS_PATTERNS:
            matches = pattern.findall(query)
            keywords.update([m.strip() for m in matches if m.strip()])
        
        # 添加中文关键词（去除停用词）
        chn_chars = set(re.findall(r'[\u4e00-\u9fff]', query))
        stop_chars = {'的', '了', '是', '在', '和', '与', '或', '有', '哪', '些',
                      '不', '就', '要', '也', '都', '而', '及', '等', '中', '上', '下',
                      '吗', '呢', '吧', '啊', '个', '这', '那', '什'}
        chn_chars = chn_chars - stop_chars
        
        # 添加双字词
        for i in range(len(query) - 1):
            if all('\u4e00' <= c <= '\u9fff' for c in query[i:i+2]):
                keywords.add(query[i:i+2])
        
        # 添加英文单词
        eng_words = set(re.findall(r'[a-zA-Z0-9]+', query))
        eng_stop = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at',
                    'to', 'for', 'of', 'and', 'or', 'with', 'by', 'from', 'as'}
        eng_words = eng_words - eng_stop
        keywords.update(eng_words)
        
        return sorted(list(keywords))
    
    def _extract_query_entities(self, query: str) -> Dict[str, List[str]]:
        """识别查询中的实体"""
        entities = {}
        
        for entity_type, keywords in ENTITY_TYPES.items():
            found = []
            for keyword in keywords:
                if keyword in query:
                    found.append(keyword)
            if found:
                entities[entity_type] = found
        
        return entities
    
    def _detect_question_type(self, query: str) -> str:
        """检测问题类型"""
        if any(p in query for p in ['什么', '定义', '概念', '是什么', '叫什么']):
            return 'what'
        elif any(p in query for p in ['如何', '怎么', '怎样', '步骤', '方法']):
            return 'how'
        elif any(p in query for p in ['为什么', '原因', '原理', '为什么会']):
            return 'why'
        elif any(p in query for p in ['哪里', '位置', '在哪里', '如何找到']):
            return 'where'
        elif any(p in query for p in ['配置', '参数', '设置', '选项']):
            return 'configure'
        elif any(p in query for p in ['问题', '错误', '故障', '异常', '解决']):
            return 'troubleshoot'
        else:
            return 'general'
    
    def _detect_intent(self, query: str) -> str:
        """检测用户意图"""
        # 记忆/个人信息类（从对话历史回答，不需要 RAG）
        memory_keywords = [
            '名字', '姓名', '称呼', '叫我', '我叫', '记住', '记得',
            '忘记', '忘了', '前面', '刚才', '之前', '上一句',
        ]
        if any(p in query for p in memory_keywords):
            return 'memory'
        # 问候/闲聊类
        chat_keywords = [
            '你好', '您好', '嗨', 'hello', 'hi', '早上好',
            '下午好', '晚上好', '谢谢', '感谢', '再见', '拜拜',
            '你是谁', '你能做什么', '你会什么',
        ]
        if any(p in query for p in chat_keywords):
            return 'chat'
        # 原有意图
        if any(p in query for p in ['连接', '安装', '配置', '调试']):
            return 'setup'
        elif any(p in query for p in ['问题', '错误', '故障', '异常']):
            return 'troubleshoot'
        elif any(p in query for p in ['计算', '测量', '如何计算']):
            return 'calculation'
        elif any(p in query for p in ['什么', '定义', '原理']):
            return 'information'
        elif any(p in query for p in ['导入', '导出', '打开']):
            return 'file_operation'
        else:
            return 'general'
    
    def _calculate_confidence(self, analysis: Dict[str, Any]) -> float:
        """计算分析置信度"""
        score = 0.0
        
        # 关键词数量
        score += min(len(analysis['keywords']) * 0.1, 0.3)
        
        # 实体数量
        score += min(len(analysis['entities']) * 0.15, 0.3)
        
        # 是否识别到问题类型
        if analysis['question_type'] != 'general':
            score += 0.2
        
        # 是否识别到意图
        if analysis['intent'] != 'general':
            score += 0.2
        
        return min(score, 1.0)