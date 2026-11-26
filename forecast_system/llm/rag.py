"""
大模型接入层 —— 轻量检索增强（RAG）

不引入向量数据库，也不依赖 sklearn：用 numpy 实现 TF-IDF + 余弦相似度。
知识库直接来自项目里已有的真实记录文件：

  * PYQTUIv7/EvaluationRecord.txt  —— 65 个区域的测试集 MAE / RMSE / MRE
  * PYQTUIv7/OceanNum.txt          —— 每个区域的海域像素数
  * PYQTUIv7/FitRecord.txt         —— 每个区域的状态方程系数 a/b/c

这样模型在解释预报时，可以先检索「该区域历史误差有多大」再给结论，
而不是凭空猜测可信度 —— 这是 RAG 在本项目里最自然的落点。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# 中英文混合分词：英文按单词，数字按数值，中文切单字 + 二元组
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*|\d+\.?\d*|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    for m in _TOKEN_RE.finditer(text or ""):
        t = m.group(0)
        if _CJK_RE.match(t):
            tokens.extend(t)                                   # 单字
            tokens.extend(t[i:i + 2] for i in range(len(t) - 1))  # 二元组
        else:
            tokens.append(t.lower())
    return tokens


@dataclass
class Document:
    """知识库中的一条记录。"""

    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class RetrievedDoc:
    text: str
    score: float
    meta: dict = field(default_factory=dict)


class TfidfIndex:
    """一个极简 TF-IDF 索引，库规模在几千条以内时足够快。"""

    def __init__(self, documents: Optional[List[Document]] = None):
        self.documents: List[Document] = []
        self.vocab: dict = {}
        self.idf: np.ndarray = np.zeros(0)
        self.matrix: np.ndarray = np.zeros((0, 0))
        if documents:
            self.build(documents)

    # ---------------- 建索引 ----------------
    def build(self, documents: List[Document]) -> "TfidfIndex":
        self.documents = list(documents)
        if not self.documents:
            self.vocab, self.idf, self.matrix = {}, np.zeros(0), np.zeros((0, 0))
            return self

        tokenized = [tokenize(d.text) for d in self.documents]
        vocab = {}
        for toks in tokenized:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab

        n_docs, n_terms = len(self.documents), len(vocab)
        counts = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row, toks in enumerate(tokenized):
            for t in toks:
                counts[row, vocab[t]] += 1.0

        # 文档频率 → IDF（加一平滑，避免除零）
        df = (counts > 0).sum(axis=0).astype(np.float32)
        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

        tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-9)
        matrix = tf * self.idf
        # 行 L2 归一化，之后内积即余弦相似度
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = matrix / np.maximum(norms, 1e-9)
        return self

    # ---------------- 检索 ----------------
    def retrieve(self, query: str, k: int = 3) -> List[RetrievedDoc]:
        if not self.documents or self.matrix.size == 0:
            return []

        counts = np.zeros(len(self.vocab), dtype=np.float32)
        toks = tokenize(query)
        hit = 0
        for t in toks:
            idx = self.vocab.get(t)
            if idx is not None:
                counts[idx] += 1.0
                hit += 1
        if hit == 0:
            return []

        tf = counts / max(counts.sum(), 1e-9)
        vec = tf * self.idf
        norm = np.linalg.norm(vec)
        if norm < 1e-9:
            return []
        scores = self.matrix @ (vec / norm)

        k = max(1, min(int(k), len(self.documents)))
        order = np.argsort(-scores)[:k]
        return [
            RetrievedDoc(text=self.documents[i].text, score=float(scores[i]),
                         meta=self.documents[i].meta)
            for i in order
            if scores[i] > 0
        ]


# --------------------------------------------------------------------------
# 从项目里已有的记录文件构建知识库
# --------------------------------------------------------------------------
def _read_lines(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    except OSError:
        return []


def build_knowledge_base(record_dir: str, include_stats: bool = True) -> List[Document]:
    """
    读取 EvaluationRecord / OceanNum / FitRecord 三个文件，生成知识库文档。

    record_dir 通常是 PYQTUIv7 目录；文件不存在时对应部分静默跳过，
    返回的可能是空列表（调用方需自行判断）。
    """
    docs: List[Document] = []

    # 1) 每个区域的测试集误差
    for line in _read_lines(os.path.join(record_dir, "EvaluationRecord.txt")):
        m = re.match(
            r"^\s*(\d+_\d+)\s+test_loss_mae\s+([\d.eE+-]+),\s*test_rmse\s+([\d.eE+-]+),\s*test_mre\s+([\d.eE+-]+)",
            line,
        )
        if not m:
            continue
        region, mae, rmse, mre = m.groups()
        try:
            mae_f, rmse_f, mre_f = float(mae), float(rmse), float(mre)
        except ValueError:
            continue
        # 用误差量级给出可读的可靠性标签
        if mae_f < 0.5:
            level = "误差较低，预报相对可靠"
        elif mae_f < 0.8:
            level = "误差中等"
        else:
            level = "误差偏高，使用时应谨慎"
        docs.append(
            Document(
                doc_id=f"eval:{region}",
                text=(
                    f"区域 {region} 的测试集预报误差为 MAE={mae_f:.4f}、RMSE={rmse_f:.4f}、"
                    f"MRE={mre_f:.6f}，{level}。"
                ),
                meta={"kind": "evaluation", "region": region, "mae": mae_f,
                      "rmse": rmse_f, "mre": mre_f},
            )
        )

    # 2) 海域像素数（判断区域是否接近全海域）
    if include_stats:
        for line in _read_lines(os.path.join(record_dir, "OceanNum.txt")):
            parts = line.split()
            if len(parts) < 2 or not re.match(r"^\d+_\d+$", parts[0]):
                continue
            region, num = parts[0], parts[1]
            try:
                n = int(num)
            except ValueError:
                continue
            ratio = n / 64.0
            if ratio >= 0.9:
                shape = "几乎全为海域，瓦片代表性好"
            elif ratio >= 0.5:
                shape = "约一半以上为海域"
            else:
                shape = "海域占比很低，统计量易受陆地影响"
            docs.append(
                Document(
                    doc_id=f"ocean:{region}",
                    text=f"区域 {region} 的 8×8 瓦片中有 {n}/64 个海域格点（{ratio:.0%}），{shape}。",
                    meta={"kind": "ocean_num", "region": region, "ocean_cells": n},
                )
            )

    # 3) 状态方程系数（解释物理耦合口径）
    for line in _read_lines(os.path.join(record_dir, "FitRecord.txt")):
        m = re.match(
            r"^\s*(\d+_\d+)\s+a\s*=\s*([\d.eE+-]+),\s*b\s*=\s*([\d.eE+-]+),\s*c\s*=\s*([\d.eE+-]+)",
            line,
        )
        if not m:
            continue
        region, a, b, c = m.groups()
        docs.append(
            Document(
                doc_id=f"fit:{region}",
                text=(
                    f"区域 {region} 的密度-温度-盐度线性状态方程拟合系数为 a={a}, b={b}, c={c}，"
                    f"即 D = a·S + b·T + c。"
                ),
                meta={"kind": "fit", "region": region, "a": a, "b": b, "c": c},
            )
        )

    return docs


def build_default_index(record_dir: str) -> TfidfIndex:
    """便捷入口：从目录构建索引；目录或文件缺失时返回空索引。"""
    return TfidfIndex(build_knowledge_base(record_dir))
