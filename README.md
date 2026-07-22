# 多模态 RAG —— 图文混合检索

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![BGE](https://img.shields.io/badge/Text-BGE--small--zh-orange)](https://github.com/FlagOpen/FlagEmbedding)
[![ResNet](https://img.shields.io/badge/Vision-ResNet--50-green)](https://pytorch.org)

在 RAG 系统中加入图片检索。文字用 BGE（512维），图片用 ResNet-50（2048维），图文之间的桥是**元数据关联**——每张图片带着它在文档中的上下文文字。用户搜"细胞膜的结构"，系统返回最相关的文字段落 + 对应的示意图。

## 核心概念

CLIP 的核心思想：**文字编码器和图像编码器被训练得把"语义相同"的图文映射到向量的同一区域。**

本项目使用两个独立编码器 + 元数据桥接：
- 文字 → BGE (512维) → FAISS 文本索引
- 图片 → ResNet-50 (2048维) → FAISS 图片索引
- **图文的"桥"**：每张图的上下文文字描述——文字检索命中 → 自动带出关联图片

## 检索示例

| 搜索 | #1 命中 | 返回类型 |
|---|---|---|
| "细胞的结构是什么样的" | 细胞膜结构示意图 | [文+图] |
| "Transformer 注意力" | Transformer 架构图 | [文+图] |
| "Python 语言特点" | Python 概念图 | [文+图] |
| "检索增强生成流程" | RAG 流水线图 | [文+图] |
| "卷积特征提取" | CNN 卷积操作示意 | [文+图] |

每条检索结果都同时返回文字段落和关联图片。

## 快速开始

```bash
pip install torch torchvision faiss-cpu sentence-transformers modelscope pillow
python multimodal_rag.py
```

## 与前四个项目的关系

| 项目 | 技能 |
|---|---|
| Mini-Agent | Agent 架构 |
| RAG 系统 | 纯文本检索 + 评测 |
| LoRA 微调 | 模型微调 |
| nanoGPT | Transformer 从零实现 |
| **多模态 RAG** | **图文跨模态检索** |
