# EvolveLab：面向蛋白质定向进化的科学智能体

可编辑实验报告见 [Markdown 报告](docs/experiment_report.md)，包含方法、真实结果、失败分析和每轮 Top-10。Markdown 与现有 PDF 模板独立维护。

**当前实验是规则 Agent 消融，未调用真实 LLM。** 项目包含可启用的 OpenAI 兼容 LLM 提案接口，未将规则生成的说明冒充为 LLM 结果。本项目可以完成作业的大部分要求；严格满足“真实 LLM Agent 比较”仍需配置服务并补跑实验。

逐项验收与七个加分项的严格状态见 [要求复核](docs/REQUIREMENTS_AUDIT.md)。本次重新计算全部360条实验推荐快照，与保存结果一致；补充位点/残基频率及分突变阶数描述统计。后者不是等预算的单/双/多突变优化对照。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 已附实验结果；重新下载数据、训练、实验和生成报告：
.\.venv\Scripts\python.exe -m evolvelab.cli all
# 运行完整性与 API 测试：
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# 启动网页与 API：
.\.venv\Scripts\python.exe -m evolvelab.cli serve --port 8000
```

打开 <http://127.0.0.1:8000>，API 文档为 <http://127.0.0.1:8000/docs>。

**局域网/公网访问已支持。** 本机演示用 `start.ps1`；同一局域网用 `start.ps1 -Lan` 或 `python -m evolvelab.cli serve --host 0.0.0.0 --port 8000`，其他设备访问你的实际局域网IP。可设置 `EVOLVE_USERNAME` / `EVOLVE_PASSWORD` 启用浏览器密码登录。公网提供 Docker Compose + Caddy HTTPS 部署文件，配置强制密码登录、默认关闭 LLM。详细步骤、网络条件和当前验证范围见 [部署说明](docs/DEPLOYMENT.md)。尚未实际对外发布。

macOS/Linux 使用 `.venv/bin/python`。报告需要中文 TrueType 字体：Windows 自动使用 SimHei；其他平台可将合法取得的 `NotoSansSC-Regular.ttf` 放到 `assets/`，或自行修改字体路径。数据下载需要网络；源文件校验通过后缓存在 `data/raw/`，后续训练和演示均离线运行。

本地附带预计算 JSON/CSV/PDF，初次使用仍需要执行 `prepare` 和 `train` 生成数据分区和模型文件，或者直接执行 `all`。启动服务后，单次预测不会泄露隐藏实测 fitness。网页“运行实验”会调用回顾性实验器，按批次揭晓标签。

分步命令：

```powershell
python -m evolvelab.cli prepare
python -m evolvelab.cli train
python -m evolvelab.cli experiment --seeds 11,29,47 --rounds 3 --k 10
python -m evolvelab.cli report
# 重新导出位点/残基/突变阶数描述分析：
python -m evolvelab.cli analyze
# 重新训练并核对已有实验的选中编码、预测快照与源数据：
python -m scripts.audit
```

使用虚拟环境激活后可直接运行以上 `python` 命令。`requirements-lock.txt` 记录本次实际使用的直接依赖版本；`requirements.txt` 为兼容范围。报告内容对应默认三轮、每轮十条配置，修改轮次/批量后请同步修改报告模板。

## 数据与问题

- **目标**：提高 GB1 的结合 fitness；WT=1，越高越好。
- **原始数据**：Wu et al., eLife 2016, [doi:10.7554/eLife.16965](https://doi.org/10.7554/eLife.16965)，由 [FLIP](https://github.com/J-SNACKKB/FLIP/tree/main/splits/gb1) 分发。
- **固定源版本**：Git blob `ab203c77b591cec9cac8263afcc1ea172c979d8b`；下载程序验证 Git SHA1，并将 SHA256 写入 `data/manifest.json`。
- **实测变体**：149,361 条；四个位点 39/40/41/54，四残基编码 WT 为 `VDGV`。
- **完整序列**：使用源文件 WT 前 56 aa，统一去掉较长融合尾部；不是任意蛋白推荐器。
- **划分**：seed=42；train=768（含 WT）、validation=384、test=2,048、未知实测 pool=8,000，其他记录未使用。
- 保留零分数与所有有效分数，未按 FLIP `keep` 标记预筛选，不使用官方 extrapolation splits；未证明跨蛋白/未见位点泛化。

```text
WT: MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE
YYGT / V39Y:D40Y:V54T:
    MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGYYGEWTYDDATKTFTTTE
```

## 模型与 Agent

92 维特征：每个位点的 20 类 one-hot、疏水性、近似体积、电荷。拟合 `log1p(fitness)`；比较 Ridge 与 96 棵树的 RF。baseline 只按验证集 Spearman 选择，测试集不参与选择。迭代策略预先统一使用 RF，树间离散度只作探索启发，不是校准后置信区间。

```mermaid
flowchart LR
    A[已揭晓实验] --> B[分析 Top variants 和位点相关性]
    B --> C[提出假设与候选组合]
    K[残基性质与突变规则] --> C
    C --> D[预测评分和多样性选择]
    D --> E[确定性检查]
    E --> F[仅揭晓选中候选的实测标签]
    F --> A
```

规则 Agent 按每位点相关性前六个残基加 WT 生成组合，与标签不可见的候选目录相交。位点效应来自**多突变背景中的边际相关性**，按 n/(n+8) 收缩，不能视为单点因果效应。选择使用 μ+0.35σ，加 0.08×最小 Hamming 距离/4 的批次多样性。知识策略默认限制相对 WT 的突变数 ≤3，加 0.05×同类替换比例软先验。候选不足时规则模式会明确记录回退；真实 LLM 模式不静默回退。

规则说明见 `knowledge/rules.json`，执行逻辑在 `domain.py`、`agent.py`；JSON 是可审计规范，修改规范后须同步执行常数并重跑实验。`knowledge_graph.json` 表示变体、突变、位点与实测分数关系，不把相关性写为“improves”因果关系。证据记录是模块输入/输出摘要，不声称暴露模型私有思维链。

## 已运行结果

独立测试集 n=2,048；RF 验证 Spearman 0.554，高于 Ridge 0.529。

| 模型 | 测试 Spearman | Pearson（原始分数） | MSE（log1p） | 真实 Top-20 重合率 | Top-20 中真实前10%占比 |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.541 | 0.436 | 0.0288 | 35% | 95% |
| RF | 0.555 | 0.507 | 0.0245 | 15% | 90% |

四种方法各新增 30 次实测查询（3 轮×10 条），共享初始实验与候选池；每方法独立更新已知数据。种子 11/29/47 只改变模型与随机策略，**不是独立数据集重复**。下表为第 3 轮均值，累计最佳含初始最佳 3.960。

| 方法 | 累计最佳 fitness ± SD | 当轮平均 fitness | 候选池前10%命中率 |
|---|---:|---:|---:|
| 随机筛选 | 3.960 ± 0.000 | 0.013 | 10.0% |
| 模型直接推荐 | **5.398 ± 0.000** | **1.676** | 96.7% |
| 规则 Agent | 3.960 ± 0.000 | 1.482 | 96.7% |
| 知识增强规则 Agent | 4.032 ± 0.124 | 0.940 | 100.0% |

**知识增强没有优于直接模型推荐。** 最佳VSCA（5.398）只有三处突变；不能将落后直接归因于≤3上限。初始D40S边际关联排第19，被前六残基组合规则排除，说明边际候选假设会漏检。前10%阈值取自偏斜候选池，不等于超过 WT。累计最佳天然不会下降，而当轮均值并未持续提升。

成功：`VALG`（seed29、R3）预测 0.097、实测 4.175。失败：`YKGG`（seed47、R1）预测 0.850、实测 0.172。可能涉及上位性、背景混杂与小样本模型偏差，未通过结构或真实湿实验确认机制。

## 真正启用 LLM（可选、尚未验证远程服务）

先在本地 shell 设置环境变量，不要提交密钥。`.env.example` 仅作说明，代码不自动加载 `.env`。

```powershell
$env:LLM_ENABLED="1"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="你的模型名称"
$env:LLM_API_KEY="在本地设置"
python -m evolvelab.cli serve
```

前端在规则/知识 Agent 设计模式下勾选“使用真实 LLM”。后端发送当前已知统计与约束，要求返回 JSON 假设与 20–100 个四残基编码；执行严格格式、目录、去重和突变数检查。模型输出不具备指令权限。候选不足会报错，不补造 LLM 结果。某些兼容服务不支持 `response_format`，需按服务协议调整。请求包含本任务公开的观测摘要，不包含未知池/test fitness。

默认 CLI 四方法对照仍是规则版本，网页可选 LLM 做单轮建议。真实 LLM 多轮入口也已实现（未远程实测）：配置上述环境变量后执行 `python -m evolvelab.cli experiment --llm --seeds 11,29,47 --rounds 3 --k 10`。其两种 Agent 策略启用真实提案，保存到独立的 `outputs/llm_*` 文件，不覆盖当前规则结果和报告。LLM 从最多400个由规则生成的无标签可测候选中提出假设与选择，属于“规则候选 + LLM 规划”的混合系统。记录使用的模型、提示与响应；温度与服务端实现仍可能影响复现。不要用规则结果替代真实 LLM 结果，补跑后须单独分析并更新报告。

## 目录与 API

```text
evolvelab/       数据、模型、Agent、实验器、API、CLI、报告生成
frontend/        无构建依赖的 HTML/CSS/JS 工作台
knowledge/       突变规则库
tests/           科学完整性与 API 集成检查
data/manifest.json      数据版本、哈希、划分与序列说明
outputs/metrics.json    验证与独立测试指标
outputs/experiment.json 完整三轮、四方法、三种子结果
outputs/recommendations.csv 360 条候选与揭晓前预测快照
outputs/agent_traces.json    决策证据与模块记录
outputs/summary.csv         方法/轮次均值与 SD
outputs/figures/            模型散点与进化曲线
outputs/pdf/experiment_report.pdf 5 页中文报告
docs/           一天实施计划、架构与演示讲稿
```

主要接口：`GET /api/overview`、`GET /api/results`、`GET /api/traces`、`POST /api/predict`（value）、`POST /api/recommend`（method/k/max_mutations/use_llm）、`POST /api/experiments`（seed/rounds/k）、`GET /api/experiments/{job_id}`。默认绑定 localhost，可通过 `--host`/`HOST` 改变；可选共享密码登录，公网通过HTTPS代理访问。每次重跑实验为内存任务，重启服务即清空；预计算结果保存在磁盘。共享演示不是多用户生产平台。

## 科学限制与下一步

1. 无真实 LLM 调用，不能证明 LLM 科学推理价值；下一步补等预算 LLM 与知识 LLM 对照。
2. 封闭实测池回放，不代表从任意野生型设计新蛋白，更不替代湿实验。
3. 规则、知识约束和候选空间一起改变，不能把增益/损失归因于单项规则；下一步等空间消融。
4. 三个种子共享固定分区，统计力度有限；补独立划分、单/双/多突变外推和固定预算重复实验。
5. 残基性质为粗糙先验，没有结构或保守性依据；体积、电荷为近似。
6. 源表低计数噪声未建模；预测分数经 expm1 还原不是无偏原尺度条件均值。

## GitHub 提交

本地尚未关联远程仓库。建议上传全部代码、知识库、文档、预计算结果和报告；忽略虚拟环境、原始 ZIP、处理表和 joblib，使用固定源下载脚本复现。参考 `docs/DELIVERY.md`。数据与第三方声明见 `THIRD_PARTY.md`。代码采用 MIT；第三方数据保持其原许可证。

使用 OpenAI Codex/ChatGPT 辅助需求拆分、编码、界面与报告编写；数值均由本地公开数据实验计算，没有伪造实验或真实 LLM 调用。
