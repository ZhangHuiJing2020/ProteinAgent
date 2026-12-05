# 交付与 GitHub

## 提交材料

1. 项目代码与 README：整个目录（排除 `.venv/`、临时预览、原始数据ZIP、处理后CSV、joblib）。
2. 实验报告：`outputs/pdf/experiment_report.pdf`，5页。
3. 结果：`outputs/metrics.json`、`outputs/experiment.json`、推荐CSV、曲线、证据记录。
4. 来源/使用声明：`THIRD_PARTY.md` 和报告第5页。

运行环境依赖、数据下载和训练命令均在README。不要提交API密钥或`.env`。

## 发布到自己的 GitHub 仓库

先在GitHub创建空仓库，之后在项目根目录运行：

```powershell
git init
git add .
git commit -m "Implement reproducible GB1 directed evolution workbench"
git branch -M main
# 将下一行替换成你创建的真实仓库地址：
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPO.git
git push -u origin main
```

尚未提供目标仓库，本交付没有虚构GitHub链接，也没有向外发布。若之后由助手发布，需要明确目标仓库及对应登录授权。

## 一天版本尚未满足的部分

真实LLM多轮消融未执行。当前具备LLM提案接口、多轮CLI入口和规则闭环，只能称“科学Agent原型/规则演示”。如果考核必须包含实际LLM对比，应取得可用API或本地兼容模型服务，通过`experiment --llm`补跑并分析独立结果。仅在设计台打开一次LLM，不等于完成三轮LLM对照。
