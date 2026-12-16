# HGL-Path: 语义先验与遗传优化驱动的知识图谱多跳可解释问答

HGL-Path 是《人工智能》期末课程论文的配套系统实现。它在 WebQSP 子图上完成知识图谱多跳问答（≤2 跳），并把一次本地大模型的零样本语义引导压缩为**弱先验**，由符号搜索、遗传优化、对比式检索记忆与少样本校准给出**可核查的答案、支撑路径与拒答决策**。

![证据审计台：以 WebQTest-154 为例](docs/audit_console.png)

<sub>演示界面“证据审计台”：判决印章与 τ=0.50 置信度仪、按跳数分层的证据子图、候选答案表、证据账簿、反事实探针与错例档案。</sub>

## 方法一览

```
问题 q ──► 本地 LLM（Qwen3.5-9B，零样本、单次调用、缓存）
             └─► rels（关系短语）/ type（答案类型）/ hops（跳数）
                  │
                  ├─► 关系语义先验  p(r)=0.4·s_lex+0.6·s_llm（IDF 加权重叠，下限 0.03）  (prior.py)
                  │
                  ├─► 双通道路径搜索  A*（f=g+h, 预算 600） + MCTS（PUCT c=1.1, 300 次模拟）(search.py)
                  │        └─► 路径证据 E(π)=先验均值+0.08·type−0.06·hub ─► 候选池（Top-40）
                  │
                  ├─► 遗传优化  染色体=关系序列 (r1..rh)；锦标赛 k=3、交叉 0.7、变异 0.35、精英 4；24×12 (genetic.py)
                  │
                  ├─► 对比式检索记忆  206 题 TF-IDF 近邻（top-5, sim≥0.12）；pos / neg / pos−0.5·neg (retrieval.py)
                  │
                  └─► 16 维答案级特征 ─► 原始分 s_raw ──► L2-Logistic 校准（40 题）──► 概率 p、阈值 τ 拒答 (calibrate.py, pipeline.py)
```

关键设计：**校准只附加置信度，不改变原始排序**（`apply_calibration` 不重排候选），避免 40 题小样本重排带来的排序退化。

## 证据审计层（webapp/audit.py）

在冻结的实验链路之上，演示界面增加了一层只读的“证据审计台”，不改变 `results/` 中的任何数字：

- **证据子图**：取前 5 个候选各前 2 条支撑路径，按距主题实体的跳数分层布局（0 跳 → 2 跳），边标注关系先验，可切换融合 / 词法 / LLM 三种先验视图，并补充至多 8 条同题上下文边（虚线）。
- **反事实探针**：从路径池中移除当前候选的首要支撑路径，或只保留 1 跳路径，重新跑打分与校准，比较置信度、排名与首位答案的变化，按最大跌幅给出高（≥0.30）/ 中（≥0.08）/ 低脆弱度与文字判读。
- **错例档案**：把 150 题 `full` 配置的预测按“采信 / 拒答”与“正确 / 错误”交叉分成四类——采信·命中 42、采信·误答 36（排序错误 29、候选池未召回 7）、拒答·漏答 11、拒答·避错 61，点击任一行可跳回该题的单题审计。

## 目录结构

```
HGL-Path/
├── src/hglpath/           核心库
│   ├── nlp.py             词项化：停用词/同义词/词干化/关系名去域前缀
│   ├── data.py            WebQSP 读取（parquet 或精简包）与三元组/路径结构
│   ├── llm.py             Ollama 零样本引导、缓存读写、规则回退
│   ├── prior.py           关系语义先验
│   ├── search.py          Beam / A* / MCTS 与路径打分
│   ├── genetic.py         遗传算法（关系序列染色体、解码与修复）
│   ├── retrieval.py       对比式检索记忆
│   ├── calibrate.py       Logistic 校准、ECE/Brier/AURC
│   └── pipeline.py        串联流水线、16 维特征、原始分与校准
├── scripts/
│   ├── download_data.py   从 hf-mirror 下载 WebQSP parquet
│   ├── build_llm_cache.py 生成 splits.json 与 llm_expansions.jsonl
│   ├── run_experiments.py 主实验（8 组配置）与校准器保存
│   ├── run_ablation_extra.py  补齐 full_noga / full_lex 消融
│   └── make_figures.py    生成论文图 1–4
├── webapp/
│   ├── server.py          Flask 后端（/api/questions、/api/reason、/api/errors、/api/health）
│   ├── audit.py           证据审计层：证据子图、反事实探针、错例档案（只读，不改动结果）
│   └── static/index.html  单页前端“证据审计台”：判决与置信度仪、分层证据子图、候选表、证据账簿、反事实探针、先验三视图、错例档案
├── cache/                 splits.json 与 190 条 LLM 引导缓存（随仓库提供，可离线复现）
├── data/                  webqsp_demo.json.gz（随仓库附带的精简演示子图）；完整 parquet 由 scripts/download_data.py 下载（不入库）
├── results/               主结果、消融、预测记录、校准器参数、论文图
├── docs/                  audit_console.png（界面截图，用于本 README）
├── LICENSE                MIT
└── demo/                  演示视频 demo.mp4（54 秒，1440×900，含片头片尾与步骤字幕）
```

## 环境

- Python 3.13（3.10+ 应均可）
- 依赖见 `requirements.txt`：numpy、scipy、pandas、pyarrow、networkx、matplotlib、flask
- 可选：Ollama + `local-vl:latest`（Qwen3.5-9B 量化）用于生成新的引导缓存；仓库已带缓存，**评测与演示无需启动模型**
- 全部计算可在 CPU 完成（150 题 × 10 组配置约 233 s，Ryzen 7 8845H）

## 快速开始

> 只想运行演示：`pip install -r requirements.txt` 后直接跳到第 4 步。仓库已随 `data/webqsp_demo.json.gz` 附带演示所需的 150 题测试子图与 206 题检索记忆子图（约 18 MB），缺少 parquet 时服务自动回退到它，无需联网即可启动；完整 parquet 仅在复现全量实验时需要。

```bash
pip install -r requirements.txt

# 1) 完整数据（仅复现实验需要；演示已有精简版可跳过）
python scripts/download_data.py

# 2) 引导缓存（仓库已自带 cache/，此步可跳过；如需重建且本地有 Ollama）
python scripts/build_llm_cache.py

# 3) 复现主表、消融与图
python scripts/run_experiments.py
python scripts/run_ablation_extra.py
python scripts/make_figures.py

# 4) 启动证据审计台
python webapp/server.py --port 8000
# 浏览器打开 http://127.0.0.1:8000 ，或直接 POST /api/reason {"qid": "WebQTest-154"} / GET /api/errors
```

## 主要结果（WebQSP 150 题测试子集）

| 配置 | Hits@1 | MRR | 候选池召回 | ECE↓ | Brier↓ | AURC↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Beam（词法先验） | 0.1467 | 0.1852 | 0.3000 | 0.3587 | 0.2745 | 0.7424 |
| A*（词法先验） | 0.1867 | 0.2260 | 0.3467 | 0.3726 | 0.3047 | 0.6768 |
| MCTS（词法先验） | 0.1533 | 0.1938 | 0.3867 | 0.3725 | 0.2831 | 0.7209 |
| A*+MCTS+GA（词法先验） | 0.1667 | 0.2116 | 0.4200 | 0.4129 | 0.3233 | 0.7166 |
| A*+MCTS+LLM 先验 | 0.2933 | 0.3889 | 0.6867 | 0.4284 | 0.3687 | 0.5700 |
| A*+MCTS+GA+LLM 先验 | 0.3067 | 0.3965 | 0.7067 | 0.4226 | 0.3729 | 0.5644 |
| HGL-Path（未校准，full_raw） | 0.3533 | 0.4437 | 0.7133 | 0.3945 | 0.3635 | 0.4892 |
| **HGL-Path（完整，τ=0.5）** | **0.3533** | **0.4437** | **0.7133** | **0.1645** | **0.2066** | **0.4253** |

完整配置 τ=0.5 时覆盖率 0.5200、选择性准确率 0.5385、幻觉率 0.4615；τ=0.9 时覆盖率 0.1667、准确率 0.8000、幻觉率 0.2000。消融（表 6）：去对比检索 Hits@1 −4.66、去遗传优化 −2.00、去校准 ECE 0.3945 / AURC 0.4892、去 LLM 引导 Hits@1 0.2067。

逐项数字见 `results/main_results.csv`、`results/ablation_all.csv`、`results/predictions.json`。

## 演示

- 运行 `python webapp/server.py --port 8000`，访问 `http://127.0.0.1:8000`。界面分为“单题审计”和“错例档案”两个页签。
- 单题审计页的内置示例题默认选中 `WebQTest-154`（*what instruments did louis armstrong play* → `cornet`，校准置信度 60.9%），页面依次给出：判决印章与带 τ=0.50 刻度的置信度仪、分层证据子图（支持融合 / 词法 / LLM 三视图与节点点击切换）、候选答案表、所选候选的证据账簿与反事实探针、右栏的语义引导 / 先验对照 / 搜索轨迹 / 九维特征。
- 错例档案页列出 150 题按四类归档的全部结果（108 条错例），可按类别筛选，点击任一行回到该题的单题审计。
- 演示视频见 `demo/demo.mp4`（54 秒，片头标题卡 + 内嵌中文步骤字幕 + 收尾卡）：`WebQTest-154`（采信·命中，60.9%，切换三种先验视图）→ 点击候选 `trumpet` 查看其账簿与反事实探针（移除首要路径后 0.674 → 0.364）→ 候选 #3 `brass instrument` 在 1 跳截断后消失 → `WebQTest-655`（置信度 3.9%，拒答·避错）→ `WebQTest-666`（78.4% 误答，1 跳截断后首位回到金标 `south america` 0.979）→ 错例档案四类统计（误答 36 / 漏答 11 / 避错 61 / 命中 42）→ 点击错例回到单题审计。

## 引用

雷璐. 语义先验与遗传优化驱动的知识图谱多跳可解释问答[R]. 广州: 华南农业大学, 2026. 《人工智能》期末课程论文.
