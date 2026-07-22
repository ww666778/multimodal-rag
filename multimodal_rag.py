"""多模态 RAG：图文混合检索。

PDF/文档 → 提取文字块 + 图片 → 双索引 → 统一检索 → 返回 [文字, 图片]。
文字用 BGE (512维)，图片用 ResNet-50 (2048维)。
图文之间的"桥"是元数据：每张图片关联它在文档中的上下文文字。
"""

import os
import json
import torch
import faiss
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torchvision.models as tv_models
import torchvision.transforms as transforms

# ── 环境切换 ──
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELSCOPE_CACHE = os.path.join(os.environ.get("MODELSCOPE_CACHE",
    os.path.expanduser("~/.cache/modelscope")))


# ══════════════════════════════════════════
# ① 图像编码器：ResNet-50 → 2048 维特征
# ══════════════════════════════════════════

class ImageEncoder:
    """ResNet-50 倒数第二层作为图像特征。"""

    def __init__(self):
        self.model = tv_models.resnet50(weights="DEFAULT")
        self.model.fc = torch.nn.Identity()  # 去掉分类头
        self.model.eval().to(DEVICE)

        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def encode(self, image):
        """单张 PIL Image → 2048 维向量。"""
        tensor = self.preprocess(image).unsqueeze(0).to(DEVICE)
        features = self.model(tensor)
        features = features / features.norm(dim=-1, keepdim=True)  # L2 归一化
        return features.cpu().numpy().flatten()

    @torch.no_grad()
    def encode_batch(self, images):
        """批量编码。"""
        tensors = torch.stack([self.preprocess(img) for img in images]).to(DEVICE)
        features = self.model(tensors)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy()


# ══════════════════════════════════════════
# ② 文字编码器：BGE-small-zh → 512 维
# ══════════════════════════════════════════

class TextEncoder:
    """BGE Embedding——复用 RAG 项目的同款模型。"""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        # BGE 模型已在之前的项目中缓存到了 ModelScope
        bge_path = None
        cache_root = os.path.expanduser("~/.cache/modelscope/models")
        for root, dirs, files in os.walk(cache_root):
            if "bge-small-zh" in root and "model.safetensors" in files:
                bge_path = root
                break
        if bge_path is None:
            from modelscope import snapshot_download
            bge_path = snapshot_download("BAAI/bge-small-zh-v1.5")

        self.model = SentenceTransformer(bge_path)
        self.dim = self.model.get_sentence_embedding_dimension()

    @torch.no_grad()
    def encode(self, texts):
        """文本列表 → 向量数组。"""
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(texts, show_progress_bar=False)
        # L2 归一化（使内积等价于余弦相似度）
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
        return embeddings / norms


# ══════════════════════════════════════════
# ③ 生成测试数据：带中文描述的图片 + 文字文档
# ══════════════════════════════════════════

def create_test_dataset():
    """生成 8 张概念图 + 中文描述 + 配套文档。"""
    os.makedirs("data/images", exist_ok=True)

    # 每张图片的定义：文件名、绘制的形状/颜色、中文描述
    concepts = [
        {
            "file": "cell_membrane.png",
            "color": (100, 180, 255),
            "shape": "cell",
            "title": "细胞膜结构示意图",
            "description": "细胞膜是包围在细胞外面的一层薄膜，主要由磷脂双分子层和蛋白质组成。"
                          "磷脂分子排列成双层结构，亲水头部朝外，疏水尾部朝内。"
                          "膜蛋白镶嵌在磷脂双分子层中，负责物质运输和信号传递。",
        },
        {
            "file": "neural_network.png",
            "color": (255, 180, 100),
            "shape": "network",
            "title": "神经网络结构",
            "description": "神经网络由输入层、隐藏层和输出层组成。每个神经元接收上一层"
                          "的输出，经过加权求和和激活函数后传递给下一层。"
                          "深度学习使用多层隐藏层来提取数据的层次化特征表示。",
        },
        {
            "file": "transformer_architecture.png",
            "color": (150, 255, 150),
            "shape": "blocks",
            "title": "Transformer 架构图",
            "description": "Transformer 由编码器和解码器堆叠而成。每个编码器层包含"
                          "多头自注意力机制和前馈神经网络。位置编码用于捕捉序列顺序信息。"
                          "自注意力公式为 Attention(Q,K,V)=softmax(QK^T/√d_k)V。",
        },
        {
            "file": "rag_pipeline.png",
            "color": (255, 200, 200),
            "shape": "flow",
            "title": "RAG 检索增强生成流水线",
            "description": "RAG 流水线分为离线索引和在线查询两个阶段。离线阶段将文档"
                          "切块并编码存入向量数据库。在线阶段将用户查询编码后在向量库中"
                          "检索最相关的 Top-K 个文档块，将它们与查询一起交给 LLM 生成回答。",
        },
        {
            "file": "cnn_convolution.png",
            "color": (200, 200, 255),
            "shape": "grid",
            "title": "CNN 卷积操作示意",
            "description": "卷积神经网络使用卷积核在输入图像上滑动，每次计算局部区域的"
                          "加权和。多个卷积核可以提取不同的特征（边缘、纹理、形状等）。"
                          "池化层用于降低特征图的分辨率，减少计算量。",
        },
        {
            "file": "attention_heatmap.png",
            "color": (255, 255, 150),
            "shape": "dots",
            "title": "注意力热力图",
            "description": "自注意力机制计算序列中每个位置对其他所有位置的关注权重。"
                          "注意力权重形成一个矩阵，热力图用颜色深浅展示权重的大小。"
                          "多头注意力允许模型从不同的表示子空间学习不同的关注模式。",
        },
        {
            "file": "python_logo.png",
            "color": (100, 150, 255),
            "shape": "logo",
            "title": "Python 编程语言",
            "description": "Python 是一种解释型、面向对象的高级编程语言。它具有简洁的语法"
                          "和丰富的标准库，广泛应用于数据科学、机器学习、Web 开发等领域。"
                          "Python 的装饰器、生成器和上下文管理器是其独特的语言特性。",
        },
        {
            "file": "database_schema.png",
            "color": (200, 255, 200),
            "shape": "tables",
            "title": "数据库 Schema 设计",
            "description": "关系型数据库使用表来组织数据，每张表包含若干列（字段）。"
                          "主键用于唯一标识每条记录，外键用于建立表之间的关联。"
                          "索引可以加速查询但会增加写入开销。向量数据库专门为高维向量检索优化。",
        },
    ]

    dataset = []
    for i, c in enumerate(concepts):
        # 生成图片
        img = Image.new("RGB", (400, 300), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        # 根据形状画不同的图
        if c["shape"] == "cell":
            draw.ellipse([100, 50, 300, 250], outline=c["color"], width=3)
            draw.ellipse([160, 110, 240, 190], outline=c["color"], width=2, fill=(255, 240, 240))
            for angle in range(0, 360, 45):
                import math
                x = 200 + 100 * math.cos(math.radians(angle))
                y = 150 + 100 * math.sin(math.radians(angle))
                draw.ellipse([x-15, y-15, x+15, y+15], outline=c["color"], width=2)

        elif c["shape"] == "network":
            nodes = [(200, 50), (100, 150), (300, 150), (80, 250), (200, 200), (320, 250)]
            for j, (x1, y1) in enumerate(nodes[:3]):
                for x2, y2 in nodes[3:]:
                    draw.line([x1, y1, x2, y2], fill=(200, 200, 200), width=1)
            for x, y in nodes:
                draw.ellipse([x-20, y-20, x+20, y+20], fill=c["color"], outline=(0, 0, 0))

        elif c["shape"] == "blocks":
            colors_block = [(255, 150, 150), (150, 255, 150), (150, 150, 255), (255, 255, 150)]
            for j in range(4):
                y = 40 + j * 65
                draw.rectangle([40, y, 360, y+50], fill=colors_block[j], outline=(0, 0, 0))
                draw.text((160, y+15), f"Layer {j+1}", fill=(0, 0, 0))

        elif c["shape"] == "flow":
            for j in range(4):
                y = 40 + j * 60
                color = [(255, 200, 200), (200, 255, 200), (200, 200, 255), (255, 255, 200)][j]
                draw.rectangle([80, y, 320, y+40], fill=color, outline=(0, 0, 0))
                if j < 3:
                    draw.polygon([195, y+40, 205, y+40, 200, y+52], fill=(100, 100, 100))

        elif c["shape"] == "grid":
            for row in range(5):
                for col in range(5):
                    x, y = 80+col*50, 40+row*50
                    shade = 150 + (row+col) * 10
                    draw.rectangle([x, y, x+45, y+45], fill=(shade, shade, 255), outline=(0, 0, 0))
            draw.rectangle([130, 90, 180, 140], fill=(255, 100, 100), outline=(0, 0, 0))
            draw.text((140, 108), "3x3", fill=(255, 255, 255))

        elif c["shape"] == "dots":
            import random as rnd
            rnd.seed(42)
            for j in range(60):
                x = rnd.randint(30, 370)
                y = rnd.randint(30, 270)
                r, g, b = rnd.randint(0, 255), rnd.randint(0, 100), rnd.randint(0, 100)
                size = rnd.randint(5, 25)
                draw.ellipse([x, y, x+size, y+size], fill=(r, g, b))

        elif c["shape"] == "logo":
            draw.rectangle([80, 80, 320, 220], fill=c["color"], outline=(0, 0, 0))
            draw.text((140, 130), "Python", fill=(255, 255, 255))

        elif c["shape"] == "tables":
            for j in range(3):
                y = 50 + j * 70
                for k in range(5):
                    x = 50 + k * 65
                    draw.rectangle([x, y, x+60, y+50], outline=(0, 0, 0), width=1)
                    if k == 0:
                        draw.rectangle([x, y, x+60, y+50], fill=(200, 255, 200))

        img_path = f"data/images/{c['file']}"
        img.save(img_path)

        dataset.append({
            "id": f"doc_{i}",
            "image_path": img_path,
            "title": c["title"],
            "text": c["description"],
            "concept": c["shape"],
        })

    # 保存数据集
    with open("data/dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"  ✓ 生成了 {len(dataset)} 条图文数据")
    return dataset


# ══════════════════════════════════════════
# ④ 多模态索引 + 检索
# ══════════════════════════════════════════

class MultiModalRAG:
    """双索引 + 跨模态检索。"""

    def __init__(self, dataset):
        self.dataset = dataset

        print("  加载文字编码器...")
        self.text_enc = TextEncoder()
        print(f"    BGE 维度: {self.text_enc.dim}")

        print("  加载图像编码器...")
        self.img_enc = ImageEncoder()
        print(f"    ResNet 维度: 2048")

        # 构建双索引
        self._build_text_index()
        self._build_image_index()

    def _build_text_index(self):
        """所有文档的文字描述 → BGE → FAISS 文字索引。"""
        texts = [d["text"] for d in self.dataset]
        embeddings = self.text_enc.encode(texts)

        self.text_dim = embeddings.shape[1]
        self.text_index = faiss.IndexFlatIP(self.text_dim)  # 内积=余弦相似度
        self.text_index.add(embeddings.astype(np.float32))

    def _build_image_index(self):
        """所有图片 → ResNet → FAISS 图片索引。"""
        images = [Image.open(d["image_path"]) for d in self.dataset]
        embeddings = self.img_enc.encode_batch(images)

        self.img_dim = embeddings.shape[1]
        self.img_index = faiss.IndexFlatIP(self.img_dim)
        self.img_index.add(embeddings.astype(np.float32))

    def search_text(self, query, top_k=3):
        """文字查询 → 最相关的文字块。"""
        q_emb = self.text_enc.encode(query).astype(np.float32).reshape(1, -1)
        scores, indices = self.text_index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            doc = self.dataset[idx]
            results.append({
                "type": "text",
                "score": float(score),
                "title": doc["title"],
                "text": doc["text"],
                "image_path": doc["image_path"],  # 关联的图片
                "id": doc["id"],
            })
        return results

    def search_image_by_image(self, image_path, top_k=3):
        """以图搜图：上传图片 → 最相似的图片。"""
        img = Image.open(image_path)
        q_emb = self.img_enc.encode(img).astype(np.float32).reshape(1, -1)
        scores, indices = self.img_index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            doc = self.dataset[idx]
            results.append({
                "type": "image",
                "score": float(score),
                "title": doc["title"],
                "image_path": doc["image_path"],
                "id": doc["id"],
            })
        return results

    def search_hybrid(self, query, top_k=5):
        """文字查询 → 返回文字块 + 每块关联的图片。"""
        text_results = self.search_text(query, top_k=top_k)
        # 去重并收集关联图片
        seen = set()
        hybrid = []
        for r in text_results:
            if r["id"] not in seen:
                seen.add(r["id"])
                hybrid.append(r)
        return hybrid


# ══════════════════════════════════════════
# ⑤ 主流程
# ══════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  多模态 RAG：图文混合检索")
    print("=" * 60)

    # 生成测试数据（如果已有则跳过）
    if not os.path.exists("data/dataset.json"):
        print("\n生成测试图文数据...")
        dataset = create_test_dataset()
    else:
        with open("data/dataset.json", "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"\n✓ 已加载 {len(dataset)} 条已有数据")

    # 构建索引
    print("\n构建双索引...")
    rag = MultiModalRAG(dataset)

    # 测试检索
    queries = [
        "细胞的结构是什么样的",
        "Transformer 的注意力怎么算",
        "Python 语言有什么特点",
        "检索增强生成的流程",
        "卷积是怎么提取特征的",
    ]

    print(f"\n{'='*60}")
    print(f"  跨模态检索测试")
    print(f"{'='*60}")

    for query in queries:
        print(f"\n  🔍 搜索: \"{query}\"")
        results = rag.search_hybrid(query, top_k=3)
        for r, res in enumerate(results, 1):
            # 用 emoji 标记：文字 + 图片
            has_img = os.path.exists(res["image_path"])
            indicator = "[文+图]" if has_img else "[文]"
            print(f"    #{r} {indicator} {res['title']} (得分:{res['score']:.3f})")
            if res.get("text"):
                print(f"       摘要: {res['text'][:100]}...")
