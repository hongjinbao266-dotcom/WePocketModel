# WePM 离线票据审核助手

这个 Demo 使用 WePocketModel 对本地票据图片做辅助审核，并输出带证据的结构化报告。Agent 使用有限状态机根据字段完整性、政策异常和相似票据结果选择下一步，最多执行固定步数，低置信度时进入人工复核。

- Generation 抽取商户、日期、金额、币种、类别和证据文本
- Embedding 检索相似历史票据，发现疑似重复报销
- Decision 输出 `pass`、`review` 或 `reject` 的结构化概率
- 本地规则校验器检查必填字段、币种和金额上限
- 混合检索融合向量相似度、关键词、商户、金额和日期信号

![票据审核工作台](docs/workbench-preview.png)

## 运行无权重预览

```bash
python -m pip install -r demos/receipt-auditor/requirements.txt
python demos/receipt-auditor/app.py preview --output /tmp/receipt-report.html
```

预览使用六张合成票据和确定性后端，不下载模型，也不访问网络。命令会同时生成 JSON 报告。预期可以看到两张咖啡票据被标为疑似重复，超出办公用品额度的票据被标为拒绝，缺少日期的票据被转人工复核。

使用真实权重时可以运行完整评估。脚本会复用常驻模型，并记录字段精确匹配率、有效 JSON 比例、状态准确率、重复票据 Recall@3、端到端延迟和峰值显存。

```bash
python demos/receipt-auditor/scripts/real_evaluate.py \
  --model checkpoints/local-2b --device cuda:0 \
  --output /tmp/receipt-real-evaluation.json
```

在 GTX 1080 Ti、CUDA 11.8 上使用本地 2B 权重完成六张合成票据实测后，状态准确率为 1.0，字段微平均准确率为 0.9667，重复票据 Recall@3 为 1.0，PyTorch 峰值显存分配为 6.7472 GiB。平均端到端耗时约 202.6 秒，其中第一张票据包含历史向量预热。这些数据只反映合成样例，不能代表真实业务数据的总体准确率。

## 使用 WePocketModel 推理

```bash
python -m pip install -r inference/requirements.txt
hf download tencent/WePocketModel1.0-2B --local-dir checkpoints/local-2b
python demos/receipt-auditor/app.py audit \
  --model checkpoints/local-2b --device cuda:0 \
  --image demos/receipt-auditor/sample_receipts/receipt_01_meal.png \
  --image demos/receipt-auditor/sample_receipts/receipt_04_office_over_limit.png \
  --output /tmp/receipt-report.html
```

代码保持一个 WePM 模型常驻内存，复用同一视觉编码器和语言骨干完成向量检索、字段抽取和结构化决策。仓库不包含模型权重、真实票据或私有数据。

## 许可证和范围

票据图片由 `scripts/generate_samples.py` 生成，属于合成数据，不包含个人信息。这个 Demo 输出辅助审核建议和证据，保留人工复核环节，不会自动提交报销。
