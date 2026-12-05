"""Generate a five-page Chinese report directly from measured experiment artifacts."""
import json
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.lib.pagesizes import A4
from .data import ROOT
from .experiment import OUT
from .domain import sequence,WT,POSITIONS

COLORS={'random':'#bcc6cd','model':'#c19b65','rule_agent':'#8baa98','knowledge_agent':'#16765b'}
EN={'random':'Random','model':'RF direct','rule_agent':'Rule agent','knowledge_agent':'Knowledge + rules'}
CN={'random':'随机筛选','model':'模型直接推荐','rule_agent':'规则 Agent','knowledge_agent':'知识增强规则'}

def figures(artifact):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#dce5df','axes.labelcolor':'#60786b','xtick.color':'#8b9b93','ytick.color':'#8b9b93'})
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1))
    for method,color in COLORS.items():
        rows=[r for r in artifact['summary'] if r['method']==method]
        for ax,metric,title in zip(axes,('best_so_far','round_mean','top_decile_hit_rate'),('Cumulative best','Batch mean fitness','Top-decile hit rate')):
            x=[r['round'] for r in rows];y=np.array([r[metric+'_mean'] for r in rows]);sd=np.array([r[metric+'_std'] for r in rows])
            ax.plot(x,y,'o-',label=EN[method],color=color,lw=1.8,ms=4)
            ax.fill_between(x,np.maximum(0,y-sd),y+sd,color=color,alpha=.1)
            ax.set(title=title,xlabel='Round',xticks=[1,2,3]);ax.grid(axis='y',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(folder/'evolution.png',dpi=180,bbox_inches='tight');plt.close(fig)
    df=pd.read_csv(OUT/'test_predictions.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,2.9))
    axes[0].scatter(np.log1p(df.fitness),df.predicted_log1p,s=6,alpha=.3,color='#16765b',edgecolors='none')
    axes[0].plot([0,2.2],[0,2.2],'--',color='#c7b593',lw=1)
    axes[0].set(xlabel='Measured log1p fitness',ylabel='Predicted log1p fitness',title='Independent test set (n=2,048)')
    axes[1].hist(np.log1p(df.fitness),bins=45,color='#8cb49d',edgecolor='white',lw=.3)
    axes[1].set(xlabel='Measured log1p fitness',ylabel='Count',title='Strongly skewed fitness distribution')
    fig.tight_layout();fig.savefig(folder/'prediction.png',dpi=180,bbox_inches='tight');plt.close(fig)
    return folder

def build_report():
    artifact=json.loads((OUT/'experiment.json').read_text(encoding='utf-8'))
    metrics=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    # Narrative and page-4 table are audited for this specific experiment configuration.
    # Refuse to attach historical prose to a different run's tables.
    expected={'seeds':[11,29,47],'rounds':3,'k':10,'initial_observations':768,'pool_size':8000,'llm_executed':False}
    if any(artifact['config'].get(key)!=value for key,value in expected.items()):
        raise ValueError('PDF template supports only the documented default rule experiment (seeds 11,29,47; 3 x 10). Update narrative/template before reporting another configuration.')
    figs=figures(artifact)
    font_candidates=[ROOT/'assets/NotoSansSC-Regular.ttf',Path('C:/Windows/Fonts/simhei.ttf'),Path('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')]
    font=next((p for p in font_candidates if p.exists()),None)
    if font is None:
        raise RuntimeError('Chinese font missing. Place a licensed NotoSansSC TrueType font in assets/NotoSansSC-Regular.ttf.')
    pdfmetrics.registerFont(TTFont('CJK',str(font)))
    output=OUT/'pdf';output.mkdir(exist_ok=True)
    path=output/'experiment_report.pdf'
    styles={
        'title':ParagraphStyle('title',fontName='CJK',fontSize=23,leading=33,textColor=colors.HexColor('#173f30'),spaceAfter=15),
        'subtitle':ParagraphStyle('subtitle',fontName='CJK',fontSize=10,leading=16,textColor=colors.HexColor('#80948a'),spaceAfter=17),
        'h':ParagraphStyle('h',fontName='CJK',fontSize=13,leading=20,textColor=colors.HexColor('#16765b'),spaceBefore=12,spaceAfter=7),
        'body':ParagraphStyle('body',fontName='CJK',fontSize=9,leading=15,textColor=colors.HexColor('#3c5148'),spaceAfter=7,wordWrap='CJK'),
        'small':ParagraphStyle('small',fontName='CJK',fontSize=7.4,leading=11,textColor=colors.HexColor('#75867d'),spaceAfter=6,wordWrap='CJK'),
        'cell':ParagraphStyle('cell',fontName='CJK',fontSize=7.4,leading=11,textColor=colors.HexColor('#405b4e'),wordWrap='CJK'),
        'seq':ParagraphStyle('seq',fontName='Courier',fontSize=7.2,leading=11,textColor=colors.HexColor('#44745c'),spaceAfter=8)}
    story=[]
    def p(text,style='body'):story.append(Paragraph(text,styles[style]))
    def h(text):p(text,'h')
    def table(rows,widths=None,dense=False):
        data=[[Paragraph(escape(str(c)),styles['cell']) for c in row] for row in rows]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf3ed')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#c8ddd0')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),2.8 if dense else 5),('BOTTOMPADDING',(0,0),(-1,-1),2.8 if dense else 5),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#edf1ee'))]))
        story.append(t);story.append(Spacer(1,8))
    def image(name,width=495):
        from PIL import Image as PILImage
        with PILImage.open(figs/name) as im:w,hh=im.size
        story.append(Image(str(figs/name),width=width,height=width*hh/w))
    # 1
    p('面向蛋白质定向进化的<br/>科学智能体原型','title')
    p('EvolveLab / GB1 四位点结合适应度 · 一天内可复现最小实现<br/>实验报告 · 2026-12-04 · 规则 Agent 演示，无真实 LLM 调用','subtitle')
    h('1. 问题定义与交付范围')
    p('蛋白质定向进化需要在巨大序列空间内，用有限实验预算找到更优变体。GB1 的 39、40、41、54 位点存在明显上位性，单残基的有益相关性并不保证组合后的增益。本项目实现“已有实验 → 假设 → 候选设计 → 预测评分 → 虚拟实验反馈 → 重训”的闭环，并提供网页工作台、Python API、实验导出和可复现脚本。')
    p('范围声明：本轮没有 LLM API，实际比较的是随机策略、RF 直接推荐、规则 Agent 与知识增强规则 Agent。已实现 OpenAI 兼容的可选 LLM 提案接口，但未运行真实 LLM 实验。不能把本报告结果当作“LLM 科学家思维”证据。')
    h('2. 数据集、序列与来源')
    m=artifact['manifest'];counts=m['split_counts']
    p(f'采用 Wu 等（2016）的 GB1 四位点结合实验，经 FLIP 公共仓库获取。原文件有 {m["source_rows"]:,} 条实测变体，清洗后 {m["valid_unique_rows"]:,} 条唯一有效记录；剔除非法/缺失 fitness 或异常残基，保留零值。本次无需剔除记录，也没有重复键。原始 fitness 为非负结合分数，越大越好，WT=1.0。')
    p('序列使用源文件野生型的前 56 aa；较长 PDB/融合尾部统一省略。四残基编码 VDGV 对应 V39/D40/G41/V54，所有变体只修改这四个位点。')
    p(WT,'seq')
    table([['分区','数量','使用方式'],['已知实验 / train',counts['train'],'包含 WT；每个方法共享相同起点'],['validation',counts['validation'],'仅用于 baseline 选择'],['独立 test',counts['test'],'仅评估；不参与迭代实验器'],['未知实测候选池',counts['pool'],'序列公开；选中后才揭晓真实标签'],['未使用记录',counts['unused'],'保留供后续扩展']], [128,62,305])
    p('随机种子 42 生成互斥划分，不按 fitness 过滤或分层；不是 FLIP 官方外推划分。使用完整表的有效分数，未采用其 keep 筛选标记，低计数和测量噪声仍是局限。仅 4 位点随机插值，不代表对其他位点或其他蛋白的泛化。','small')
    p('数据追溯：Git blob '+m['source_git_blob']+'<br/>SHA256 '+m['source_sha256'],'small')
    story.append(PageBreak())
    # 2
    p('预测模型与科学工作流','title')
    h('3. 轻量 baseline 与独立测试')
    p('每条序列只编码四个变异位点：20 维 one-hot + Kyte-Doolittle 疏水性 + 侧链体积 + 近似电荷，共 92 维。目标使用 log1p(fitness)，以减轻长尾分布影响。比较 Ridge（alpha=10）与 Random Forest（96 棵树、min_samples_leaf=2、max_features=0.8）。按验证集 Spearman 选中 RF；未根据测试结果调参。')
    table([['模型','验证 ρ','测试 ρ','测试 r','MSE log1p','Top-20 重合'],*[ [name, f'{metrics["validation"][key]["spearman"]:.3f}',f'{metrics["test"][key]["spearman"]:.3f}',f'{metrics["test"][key]["pearson_raw"]:.3f}',f'{metrics["test"][key]["mse_log1p"]:.4f}',f'{metrics["test"][key]["top20_overlap"]:.0%}'] for key,name in [('ridge','Ridge'),('forest','RF')]]],[67,65,65,65,100,133])
    p('ρ 为 Spearman，r 为原始 fitness 空间 Pearson；MSE 在 log1p 空间计算。Top-20 重合率 = 预测 Top-20 与真实 Top-20 的交集 / 20。RF 的“预测 Top-20 落入真实前 10%”精确率为 90%，但极值重合率仅 15%；Ridge 为 35%。模型选择目标与极值筛选目标并不一致。','small')
    image('prediction.png')
    h('4. 模块化 Agent 与知识增强')
    p('Data Analyst：读取当前已揭晓实验与 Top-5；Hypothesis Generator：对多突变背景中的残基边际 log1p 相关性做 n/(n+8) 收缩；Mutation Designer：每位点前 6 个相关残基加 WT 做组合，并与未知目录相交；Fitness Evaluator：仅向 RF 传入序列；Scientific Critic：检查标准氨基酸、四位点范围、去重、突变数与实验可测性。反馈只在整批选择完成后加入训练。')
    p('规则 Agent 使用 a(x)=μ(x)+0.35σ(x)，再以 0.08×最小批次 Hamming 距离/4 增加多样性。知识增强增加相对 WT 的 ≤3 处突变硬约束，以及 +0.05×同类替换比例的软先验；属性分组包括疏水、芳香、极性、正电、负电、特殊残基。规则库随代码交付，图谱导出包含 Variant-contains-Mutation、Mutation-occurs_at-Position 与实测分数关系。')
    p('σ 是 RF 各棵树在 log1p 空间的标准差，未经校准，不能称为置信区间。历史边际相关不是单点因果效应；保守替换也不保证有益。可选 LLM 仅负责 JSON 假设/候选提案，之后仍需确定性验证与评分；接口失败不静默伪装为 LLM 结果。','small')
    story.append(PageBreak())
    # 3
    p('三轮虚拟实验与方法比较','title')
    h('5. 固定预算的回顾性实验')
    p('每个方法从相同的 768 条初始实验出发，每轮新增 10 条、共 3 轮，共享 8,000 条未知实测候选目录。每种方法有独立的已知集与实验器；每批选择后才揭晓真实 fitness，并重训 RF。测试集从不进入实验器。RF 在迭代中为预先指定的模型，以便统一比较探索策略，不随 test 表现切换。')
    p('使用 11、29、47 三个种子改变 RF 随机性与随机策略，初始分区相同。均值±标准差只是同一数据条件下的描述，不能当作独立数据重复或统计显著性结论。所有策略超参数预先固定。知识策略改变了可选空间，消融比较的是整套策略，不是单独一条知识的因果作用。')
    image('evolution.png')
    table([['方法','R1 最佳','R2 最佳','R3 最佳 ± SD','R3 批次均值','R3 前10%命中'],*[[CN[method],*[f'{next(r for r in artifact["summary"] if r["method"]==method and r["round"]==i)["best_so_far_mean"]:.3f}' for i in (1,2)],f'{next(r for r in artifact["summary"] if r["method"]==method and r["round"]==3)["best_so_far_mean"]:.3f} ± {next(r for r in artifact["summary"] if r["method"]==method and r["round"]==3)["best_so_far_std"]:.3f}',f'{next(r for r in artifact["summary"] if r["method"]==method and r["round"]==3)["round_mean_mean"]:.3f}',f'{next(r for r in artifact["summary"] if r["method"]==method and r["round"]==3)["top_decile_hit_rate_mean"]:.0%}'] for method in COLORS]],[87,55,55,103,90,105])
    p('模型直接推荐的累计最佳达到 5.398，高于初始最佳 3.960；规则 Agent 保持 3.960；知识增强规则达到 4.032±0.124，随机策略未超过初始最佳。知识策略 R3 命中率 100%，但“前 10%”阈值来自高度偏斜的候选池，不等价于超过 WT 或找到极值。')
    h('6. 成功与失败都需要解释')
    p('模型找到的 VSCA 实测为 5.398，仅含 D40S/G41C/V54A 三处突变；不能将知识策略落后简单归因于 ≤3 突变上限。初始位点40的 S 相关性仅排第19，被前六残基组合规则排除，直接暴露边际假设的漏检风险。R3 批次均值未逐轮提升；累计最佳单调只是指标定义。')
    from .analysis import recommendation_analysis
    from .data import load_partitions
    analysis=recommendation_analysis(artifact,load_partitions()['pool'],OUT)
    site_rows=[r for r in analysis['position_analysis'] if r['method']=='knowledge_agent']
    frequency='、'.join(f'{r["position"]}位 {r["mutation_rate"]:.1%}' for r in site_rows)
    p(f'位点集中度：知识策略共90次推荐的变异频率为 {frequency}，较多保留41位G。仅四个位点可变，不能据此宣称发现新关键位点；跨种子重复计数，频率仅描述策略偏好。分突变阶数统计已导出，但不是等预算阶数优化对照。','small')
    story.append(PageBreak())
    # 4
    p('每轮 Top-10 与序列示例','title')
    p('以下展示知识增强规则 Agent、seed=11 的全部三轮推荐；排序为策略选取次序，预测值是实验揭晓前快照。全部方法、全部种子的 360 条推荐见 recommendations.csv。','small')
    rows=[['轮/序','四位点编码','突变方案','预测 fitness','实测 fitness']]
    for trial in artifact['trials']:
        if trial['method']=='knowledge_agent' and trial['seed']==11:
            for r in trial['recommendations']:
                rows.append([f'{trial["round"]}/{r["rank"]:02d}',r['key'],r['mutations'],f'{r["predicted_fitness"]:.3f}',f'{r["fitness"]:.3f}'])
    table(rows,[38,70,207,90,90],dense=True)
    examples=[r for t in artifact['trials'] if t['method']=='knowledge_agent' and t['seed']==11 and t['round']==1 for r in t['recommendations'][:2]]
    for r in examples:
        p(f'{r["key"]} / {r["mutations"]}','small');p(r['sequence'],'seq')
    story.append(PageBreak())
    # 5
    p('失败分析、边界与下一步','title')
    allrows=[r for t in artifact['trials'] if t['method']=='knowledge_agent' for r in t['recommendations']]
    success=max(allrows,key=lambda r:r['fitness']);failure=max(allrows,key=lambda r:r['prediction_error'])
    h('7. 具体案例：预测误差与上位性')
    p(f'成功发现：{success["key"]}（{success["mutations"]}），seed={success["seed"]}、第 {success["round"]} 轮，预测 {success["predicted_fitness"]:.3f}，实测 {success["fitness"]:.3f}。该策略选中了被模型低估的变体；未单独消融探索项，不能证明探索项或保守替换规则造成了增益。')
    p(f'失败案例：{failure["key"]}（{failure["mutations"]}），seed={failure["seed"]}、第 {failure["round"]} 轮，预测 {failure["predicted_fitness"]:.3f}，实测 {failure["fitness"]:.3f}。位点边际统计混合了多突变背景，高阶上位性、稀疏样本和 RF 的外推局限都可能造成高估；本实验没有直接识别其分子机制。')
    p('推荐理由来自记录下来的观测摘要、候选来源、评分项和约束检查，是可审核的决策证据，不是 LLM 私有思维链。默认流程全部由规则和模型完成，尚不能回答“LLM 是否学到科学家思维”。要回答该问题，需要真实 LLM 消融、相同候选/实验预算，以及假设质量和新颖性的独立评价。')
    h('8. 一天内交付与复现')
    p('后端 FastAPI 提供预测、下一轮推荐、异步三轮实验和下载 API；前端原生 HTML/CSS/JavaScript 提供曲线、每轮表格、完整序列与证据面板，不依赖构建工具。CLI 分离 prepare/train/experiment/report；固定源 Git blob、SHA256、划分种子和训练配置。单元与集成测试覆盖分区互斥、序列编号、隐藏标签隔离、预算、重复测量和输入验证。')
    p('运行：python -m evolvelab.cli all<br/>测试：python -m unittest discover -s tests -v<br/>启动：python -m evolvelab.cli serve --port 8000<br/>浏览器：http://127.0.0.1:8000；环境与依赖见 README 和 requirements-lock.txt。','small')
    h('9. 改进建议与自动化实验连接')
    p('先补真实 LLM 与等预算对照，再增加多次独立数据划分与突变阶数外推；采用 pairwise 特征、ESM 表征或小样本 GP 改善上位性建模，并校准不确定性。增加等候选空间的性质先验消融，区分突变上限、残基假设、UCB 和多样性各自贡献。保留一部分随机探索，避免早期假设锁定。')
    p('连接真实平台时，输出带唯一 ID 的序列/板位清单，经人工审核后提交合成和测定队列；记录批次、对照、重复、失败和测量误差，再将质量控制后的结果回写观测库。本原型不含真实设备控制或自动湿实验。')
    h('10. 资源来源与 AI 辅助声明')
    p('[1] Wu NC et al. Adaptation in protein fitness landscapes is facilitated by indirect paths. eLife 2016;5:e16965. https://doi.org/10.7554/eLife.16965（原始数据 CC BY 4.0）。<br/>[2] Dallago C et al. FLIP: Benchmark tasks in fitness landscape inference for proteins. NeurIPS Datasets and Benchmarks 2021. https://github.com/J-SNACKKB/FLIP（修改数据 AFL-3.0）。<br/>[3] Kyte J, Doolittle RF. J Mol Biol 1982;157:105-132. doi:10.1016/0022-2836(82)90515-0；侧链体积为常见近似常数，非 GB1 结构测量。<br/>[4] NumPy、pandas、SciPy、scikit-learn、FastAPI、Matplotlib、ReportLab 等工具用于数据、建模、服务和制图。<br/>[5] 使用 OpenAI Codex/ChatGPT 辅助设计与编写代码、界面、实验报告；所有数值来自本地代码执行的公开数据实验。未训练蛋白质大模型；未执行真实 LLM Agent 实验。','small')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#dce6df'));canvas.line(48,42,A4[0]-48,42)
        canvas.setFont('CJK',7);canvas.setFillColor(colors.HexColor('#8a9b90'))
        canvas.drawString(48,28,'EvolveLab / GB1 · 规则 Agent 实验 · 2026-12-04')
        canvas.drawRightString(A4[0]-48,28,f'{doc.page} / 5')
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=43,bottomMargin=53,title='面向蛋白质定向进化的科学智能体',author='EvolveLab · AI-assisted prototype')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    import pymupdf
    pdf=pymupdf.open(path)
    if len(pdf)!=5:
        raise RuntimeError(f'Report must have five pages, got {len(pdf)}. Adjust layout before delivery.')
    previews=ROOT/'tmp/pdfs';previews.mkdir(parents=True,exist_ok=True)
    for i,page in enumerate(pdf):
        page.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4)).save(previews/f'report-{i+1}.png')
    print(f'Report generated: {path} ({len(pdf)} pages)',flush=True)
    return path
