# legal-case-recommendation-system

项目4：基于深度学习的专题类案推荐系统（2021.03—2021.09）

## 功能对应
- 导出并清洗不同专题标注数据：`scripts/build_corpus.py`
- 使用 BERT 进行裁判文书标签抽取：`scripts/train_label_extractor.py`
- 计算文书库与问卷相似度：`src/lcrs/retrieval/semantic_retriever.py`
- 工程化部署返回 TopK：`POST /recommend`
- 损失函数优化：`src/lcrs/training/margin_softmax.py`（AM-Softmax）

## 快速开始
```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

## 运行链路
```bash
# 1) 清洗构建语料
python scripts/build_corpus.py --raw data/seed/cases_raw.csv --out data/processed/case_corpus.csv

# 2) 训练 BERT 标签抽取模型（margin softmax）
python scripts/train_label_extractor.py --train data/processed/case_corpus.csv --out artifacts/bert_label_extractor --model bert-base-chinese --epochs 2

# 3) 启动 API
python -m uvicorn lcrs.api.app:app --reload --app-dir src --port 8030
```

## API
- `GET /health`
- `POST /recommend`

示例请求：
```json
{
  "query_id": "Q-001",
  "claim": "公司拖欠工资并违法解除劳动关系，要求赔偿",
  "facts": "有劳动合同、工资流水、解除通知",
  "topic": "labor",
  "top_k": 3
}
```
