# 来源、许可与使用方式

## 数据

Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. *Adaptation in protein fitness landscapes is facilitated by indirect paths*. eLife 2016;5:e16965. https://doi.org/10.7554/eLife.16965 。原始数据 CC BY 4.0。

Dallago C et al. *FLIP: Benchmark tasks in fitness landscape inference for proteins*. NeurIPS Datasets and Benchmarks 2021. https://github.com/J-SNACKKB/FLIP 。本项目下载 `splits/gb1/four_mutations_full_data.csv.zip`，固定 Git blob `ab203c77b591cec9cac8263afcc1ea172c979d8b`。上游说明其修改数据使用 AFL-3.0：https://opensource.org/license/afl-3-0 。应遵守该数据许可证，本项目 MIT 不覆盖第三方数据。

本项目转换：从四残基编码重建源 WT 前56aa序列、提取突变与位点、创建自定义随机分区、log1p目标训练、按候选实测标签回放。未使用上游`keep`筛选或官方划分。结果表包含少量经选择的源fitness，应随本声明一起分享。

## 生化规则

Kyte J, Doolittle RF. A simple method for displaying the hydropathic character of a protein. J Mol Biol. 1982;157:105–132. https://doi.org/10.1016/0022-2836(82)90515-0 。疏水性值作为手工先验；侧链体积为常见近似数值；电荷按中性pH粗略处理，组氨酸电荷依环境变化。没有使用GB1三维结构或保守性证据。

## 软件

Python、NumPy、pandas、SciPy、scikit-learn、joblib、FastAPI、Uvicorn、HTTPX、Matplotlib、ReportLab、PyMuPDF、pypdf；各依赖保持其原许可证（尤其PyMuPDF遵循AGPL/商业许可，若重新分发应用应核查许可义务）。本项目代码MIT不覆盖依赖。报告生成器可替换渲染工具以适配分发要求。Windows SimHei仅用于本机PDF嵌入和渲染，不随项目分发字体文件。

## AI 辅助

OpenAI Codex/ChatGPT用于需求分析、架构设计、代码、前端、实验和报告撰写辅助。实验数值均来自代码运行，规则与知识增强未调用远程LLM。已实现可选兼容LLM接口，未验证真实API服务或进行真实LLM多轮对照。无真实湿实验、无蛋白质大模型训练。
