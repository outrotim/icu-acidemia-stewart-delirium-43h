# 保守选刊策略与三赛道核验卡（Paper 1 v6.3 — 43 院 ICU 血气酸血症与谵妄验证研究）

- **核验日期：** `2026-12-02`
- **研究基线：** 29,199 例非神经外科成人 ICU 住院（美国 43 家医院：MIMIC-IV v3.1 `n = 21,982` + eICU-CRD v2.0 42 院 `n = 7,217`，39 院复测 `n = 5,350`，35 院实测 pH `n = 2,248`），正交 Stewart 物理化学拆解 + 排除血气酸碱/氧合指标的熵校准检测加权 + 联合严格界标前压测 + 9/9 慢性阴性对照 + 114/114 六状态 Markov + 200 次两步 IIW + 竞争风险 + 改良 SOFA/39 院 APACHE-IV LOHO 对标 + 17 院本地截距再校准与 DCA；`G3.6-Adv = CLEAN_PASS`、`Gate 14 = PASS`、全链路公开代码仓就绪。
- **唯一 `NEXT_ROUTE`：** **双轨阶梯保守稳投路线** —— 首选 **Track A 试投 *Journal of Intensive Care***（若偏临床重症）或 **Track B 稳投 *International Journal of Medical Informatics***（若偏医疗信息学/无 APC 压力，优先选混合订阅模式免版面费），二梯队顺延 ***Annals of Medicine*** / ***Journal of Medical Internet Research***。

---

### 1. 路线判断
- **路线裁决：** **保守稳投（带 1 轮高性价比上限试投）**
- **前置约束确认：**
  - **已明确项：** 数据为纯美国公开重症双库（MIMIC-IV + eICU-CRD），无前瞻性 RCT 或湿实验；公开代码仓已脱敏就绪（`https://github.com/outrotim/icu-acidemia-stewart-delirium-43h`）；作者/CITI/基金声明待投稿门户填入。
  - **默认保守假设：** 底线接受中科院 2025 升级版 2 区或 JCR Q1/Q2 稳定 SCI 刊（不压至纯 ESCI/水刊）；出版模式优先保留免费订阅（Hybrid）选项以规避强制高额 APC 风险，若目标刊为全 OA 则需用户在门户提交前确认 APC 预算；允许至多 1 轮高性价比上限档试投（1–3 周快审），拒稿即无缝切换主力稳投档。
- **原因：** 本研究在公共数据库队列中属于方法学防御极强的一档（43 院双库、同步严控深镇静/病房死亡截断/不规则筛查/血气开单选择/9 项慢性阴性对照/39 院 APACHE-IV LOHO 对标/院级再校准），但外验绝对区分度温和（冻结 AUROC `0.675`、实测 pH `0.609`、APACHE-IV LOHO `0.714`）且为纯观察性设计，强冲 *Intensive Care Medicine* / *AJRCCM* / *JAMA* 初筛退稿率极高，最适合在“有明确 MIMIC/eICU 实测发文先例的 Q1 重症专科刊、综合内科刊与医学信息学顶刊”之间实施保守稳投。

---

### 2. “公共数据库不受欢迎”这一前提是否成立
- **明确证据（2026-12-02 实时 PubMed 按精确 ISSN 2024–2026 两级检索实测）：**
  - **高度排斥的期刊确实存在：** 例如 *Annals of Intensive Care*（`2110-5820`）近两年 `MIMIC/eICU + delirium`（L1）= **0 篇**，宽口径 `MIMIC/eICU`（L2）亦为 **0 篇**。
  - **但“全盘拒收公共库”并不成立：** 同期 *International Journal of Medical Informatics*（`1386-5056`）实测 L2 = **48 篇**（如 PMID `43050769`, `42994283`）；*Journal of Medical Internet Research*（`1438-8871`）L1 = **1 篇**（PMID `40537091`）、L2 = **38 篇**；*JMIR Medical Informatics*（`2291-9694`）L1 = **1 篇**（PMID `41672478`）、L2 = **31 篇**；*Critical Care*（`1364-8535`）L1 = **2 篇**（PMID `41787440`, `39695698`）、L2 = **27 篇**；*Journal of Intensive Care*（`2052-0492`）L2 = **12 篇**（PMID `43079667`, `42698089`）；*Annals of Medicine*（`1365-2060`）L2 = **8 篇**（PMID `42438416`, `42343869`）；*BMC Medicine*（`1741-7015`）L2 = **5 篇**（PMID `43079548`, `42995606`）。
- **间接信号（分赛道差异）：**
  - **重症顶刊（ICM / CCM / AIC）：** 将单库或模板化 MIMIC 关联视作强烈扣分项，要求前瞻性多中心数据、外部临床验证或高度反直觉的生理/治理机制；*Critical Care* 与 *Journal of Intensive Care* 虽门槛仍高，但对具备外部验证与严谨偏倚治理的多库队列有稳定录用先例。
  - **大内科/综合医学刊（*Annals of Medicine* / *BMC Medicine*）：** 排斥“单指标套 Logistic/LASSO 灌水”，但欢迎清晰回答床旁临床问题、提供外验校准与规范清单（RECORD + TRIPOD+AI）的多中心队列。
  - **医学信息学与方法学交叉刊（*IJMI* / *JMIR*）：** 将“利用 MIMIC-IV + eICU-CRD 剖析 EHR 缺失伪影、不规则筛查偏倚、跨院迁移退化与院级再校准治理”视作**直接加分项**——本研究 Track B 的核心卖点与这类期刊 Aims & Scope 高度契合。
- **目前无法证实的部分：** 各刊内部编辑部对 2026 年下半年公开数据库稿件的实时初筛拒稿率未公开披露，均标为待核实，仅以近 24 个月实测录用先例作为客观底盘。

---

### 3. 候选期刊短名单（跨三赛道 · 2026-12-02 实测核验）

> **分区口径声明：** 中国科学院文献情报中心已于 2026 年 3 月底正式停更分区表，下表**中科院分区统一报告 2025 年 3 月升级版（最终正式版）**；**XinRui Scholar（新锐学术）2026 版**系独立第三方评价，非新版中科院分区；JIF 标注对应指标年/JCR 发布年。

| 期刊（ISSN / eISSN） | 赛道与梯队 / 推荐级别 | 最新新锐分区（2026 版，独立第三方） | 最新中科院分区（2025 升级版，最终正式版） | 最新 JIF（2025 指标年 / 2026 JCR） | 出版模式 / APC / 审稿速度与预警风险 | 计量来源与核验状态 | 对公共数据库研究的态度（PubMed 2024–2026 实测） | 为什么匹配 | 主要风险 |
|---|---|---|---|---|---|---|---|---|---|
| **International Journal of Medical Informatics (IJMI)** (`1386-5056` / `1872-8243`) | 医学信息学交叉 · **主力稳投档** / **更推荐（Track B 首选）** | 医学 2 区；计算机信息系统 2 区；医学信息 3 区 | 医学 2 区；卫生保健与服务 2 区；医学信息 3 区（非 Top） | `~4.1–5.0`（JCR Q1/Q2，需机构 JCR 核准） | **Hybrid（可选传统订阅免 APC）**；OA APC 按 Elsevier 标准；审稿速度未公开标 `N/A`；无已知 WoS On Hold 风险 | 官网 `sciencedirect.com/journal/international-journal-of-medical-informatics` + 第三方转引待官方核实（2026-12-02） | **高度友好**：PubMed 2024–2026 L1 = `0`，**L2 = `48` 篇**（如 PMID `43050769`, `42994283`） | Track B 核心聚焦“缺失伪影解剖、不规则筛查 IIW、APACHE-IV 对标简约化与 17 院本地截距治理”，与 EFMI/IMIA 旗刊完全同频且可免 APC | 对方法学严谨度、外部迁移防泄露与代码可复现审查极严（本稿已过 6 轮 Codex 与严格折内插补） |
| **Journal of Intensive Care (JIC)** (`2052-0492`) | 重症医学专科 · **主力稳投档** / **更推荐（Track A 首选）** | 医学 2 区；危重病医学 2 区 | 医学 2 区；危重病医学 3 区（非 Top） | `~7.5`（JCR Q1，需机构 JCR 核准） | **全 Gold OA**（BMC/Springer Nature，APC 约 €2,200–$2,500+，需用户确认预算）；审稿相对较快；无已知 On Hold 风险 | 官网 `jintensivecare.biomedcentral.com` + 第三方转引待官方核实（2026-12-02） | **无天然排斥**：PubMed 2024–2026 L1 = `0`，**L2 = `12` 篇**（如 PMID `43079667`, `42698089`） | Track A 主打 Stewart 物理化学五轴拆解与血气酸血症动态风险，精准契合重症专科读者与 BMC 开放可复现导向 | 全 OA 需支付 APC；需在 Cover Letter 迅速区分于“普通 MIMIC 关联文” |
| **Annals of Medicine** (`0785-3890` / `1365-2060`) | 大内科/综合医学 · **主力稳投档** / **更推荐（Track A 备选主力）** | 医学 2 区；内科学 2 区 | 医学 2 区；内科学 2 区（非 Top） | `4.3–4.9`（JCR Q1，需机构 JCR 核准） | **全 Gold OA / Open Select**（Taylor & Francis，APC 约 $2,557 USD，需确认）；审稿速度 `N/A`；**投稿前须在 Clarivate MJL 现场核查无 On Hold** | 官网 `tandfonline.com/journals/iann20` + 第三方转引待官方核实（2026-12-02） | **有稳定先例**：PubMed 2024–2026 L1 = `0`，**L2 = `8` 篇**（如 PMID `42438416`, `42343869`） | 接收跨器官临床队列、风险分层与外部验证研究；对多中心临床实用结论友好 | 摘要偏好更精简（250–300 词）；APC 较高；需核查出版商组合实时 MJL 状态 |
| **Critical Care** (`1364-8535`) | 重症医学专科 · **有限试投档** / **可备选（冲高 1 轮）** | 医学 1 区 Top；危重病医学 2 区 | 医学 1 区 Top；危重病医学 2 区 | `9.3–11.4`（JCR Q1，需机构 JCR 核准） | **全 Gold OA**（BMC，高额 APC，需确认）；初审快；无 On Hold 风险 | 官网 `ccforum.biomedcentral.com` + 第三方转引待官方核实（2026-12-02） | **门槛高但有直接先例**：PubMed 2024–2026 **L1 = `2` 篇**（PMID `41787440`, `39695698`），**L2 = `27` 篇** | 本研究 43 院双库 + 生理机制拆解 + 严密偏倚压测具备试投 1 轮高分重症刊的底气 | 纯观察性 + 外验区分度温和，初审退稿风险较高；APC 高昂 |
| **Journal of Medical Internet Research (JMIR)** (`1438-8871`) | 医学信息学/数字医疗 · **有限试投档** / **可备选（Track B 试投）** | 医学 2 区 / 信息学高影响力（第三方待核） | 医学 2 区（具体小类以 2025 升级版官方表为准） | `~6.0–7.08`（JCR Q1，需机构 JCR 核准） | **全 Gold OA**（JMIR Publications，APC 偏高）；无 On Hold 风险 | 官网 `jmir.org` + 第三方转引待官方核实（2026-12-02） | **高度友好且有 L1 先例**：PubMed 2024–2026 **L1 = `1` 篇**（PMID `40537091`），**L2 = `38` 篇** | 明确欢迎 EHR 多中心临床预测治理、校准漂移与决策曲线研究 | 更偏重数字健康部署流程，且全 OA 版面费高 |
| **JMIR Medical Informatics** (`2291-9694`) | 医学信息学 · **底线保底档** / **可备选** | 第三方待官方核实（多处于 Q2/Q3） | 中科院分区层级偏低/部分年份波动（需核查本单位目录） | 待机构 JCR 实时核实（通常 Q2/Q3） | **全 Gold OA**（JMIR 体系）；对临床信息学方法学稿件接受度高 | 官网 `medinform.jmir.org` + 第三方转引待官方核实（2026-12-02） | **高度友好且有 L1 先例**：PubMed 2024–2026 **L1 = `1` 篇**（PMID `41672478`），**L2 = `31` 篇** | 若 IJMI/JMIR 未中，可作为高命中率专科信息学保底 | 分区与 JIF 明显低于 IJMI/JIC，仅作底线保底 |

---

### 4. 不推荐优先投的期刊
1. ***Annals of Intensive Care*（`2110-5820`）：** 2026-12-02 实时 PubMed 检索显示近 24 个月 `MIMIC/eICU` 录用数为 **0 篇**（L1=0, L2=0），对美系公开回顾库存在明显事实性高门槛，试投时间性价比极低。
2. ***Intensive Care Medicine*（`0342-4642` / `1432-1238`）：** 顶刊偏好前瞻性多中心 RCT、国际临床指南或机制湿实验验证；前期 R3 评审已提示纯记录性 CAM-ICU 关联稿件初筛拒稿率极高。
3. ***Computers in Biology and Medicine*（`0010-4825`）：** 已存在明确 Web of Science Core Collection 剔除/索引风险，严禁作为候选。
4. ***Scientific Reports* / 高扩张预警型全 OA 综合刊：** 性价比与学术声誉显著低于本稿实际方法学厚度（6 轮 Codex 复算 + 43 院双库 + `CLEAN_PASS`），不应无故自降层级。

---

### 5. 现有基础上的最小必要补强（A / B / C 分层）
- **A 级（投稿前必须闭环——本次全量补齐已完成/正在落地）：**
  - 完成全部参考文献 Live PubMed/CrossRef 核验并扩充至 **≥ 35 条**（消除 `E19` 短板）；
  - 跑通 `audit_medical_statcheck_forensics.py`（`FAIL = 0`）、`audit_clinical_attending_gate.py --strict`（中英 `BLOCK = 0`）、`audit_figure_sample_size_sync.py` 与 `v6.3` Cover Letter；
  - 将脱敏公开代码包 [public_release_v60](file://<PAPER1_ROOT> 推送更新至 GitHub，并由用户在门户/文末补齐作者、ORCID、PhysioNet CITI 号、基金与 COI，随后铸造 Zenodo 永久 DOI。
- **B 级（推荐追加——本次同步落地旗舰配图升级）：**
  - 将原单脚本 `matplotlib` 图件升级为符合顶刊工艺的 R `1:1 mm` 矢量层 + 模块化粉彩无框 Graphical Abstract + Illustrator 2026 四层 `.ai` 母版，并通过 5 门自动化图件审计与彩/灰双图鉴终审，显著提升 *Critical Care* / *JIC* / *IJMI* 主编第一印象。
- **C 级（明确写入 Limitation、绝不为投稿率盲目返工）：**
  - 缺乏动脉/静脉血气直接标签（eICU 已以 `PaO2 >= 60 mmHg` 代理缓解）、非美系医院外推（SICdb/HiRID 实测零 CAM-ICU 导出）、观察性设计无法区分酸血症直接神经毒性与疾病危重度或指导补碱治疗——均平静收束于唯一局限段，不启动新队列重建模。

---

### 6. 差异化竞争方案（回应“为什么不是又一篇 MIMIC 灌水文”）
- **最可辩护的 3 条实质差异：**
  1. **正交物理化学拆解而非黑箱聚类/单指标筛选：** 在 43 院双库中剥离“血气酸血症（`pH < 7.35`）”与“空信号的高氯性低 SID（`1.01 / 0.96`）”，证明复合表型 E2 纳入连续指标后完全衰减（`2Δℓ = 0.196`），并诚实剪除在联合压测与阴性对照下坍塌的探索性高张力主推主张。
  2. **同步攻克 EHR 谵妄五大系统偏倚：** 严格同侧 ±4 h `RASS >= -3` 同步（零出科后配对）、精确 ICU 离科截断（剔除 279 例病房死亡；114/114 零丢行六状态 Markov）、200 次警告审计两步 IIW、排除血气酸碱/氧合指标的危重度增强熵校准检测加权（MIMIC 34 行 `max |SMD| = 0.0215`、eICU 34 非血气行 `< 0.04` 且含 ABG 的 `APACHE-IV/APS < 0.10`），以及 **9/9 项慢性阴性对照全阴性（`P = 0.121–0.910`）**。
  3. **反套路的“简约化 + 本地校准治理”外验发现：** 在改良 SOFA 与严格折内插补 39 院 APACHE-IV LOHO 对标下，如实证明常规 3 指标（pH + 乳酸 + BUN，AUROC `0.714 / 0.640`）持平或略胜 7 指标面板（`0.713 / 0.639`）与完整 Stewart SIG，剖析 66.4% 插补造成的缺失指示伪影，并量化冻结跨院高阈值净危害与 17 院单参数本地截距更新（`|CITL| 0.430 -> 0.003`，15/17 院 Brier 改善）的治理边界。
- **不应对外使用的过度主张：** 严禁宣称“因果机制确立”“独立床旁预测工具”“全美/全球通用零再校准模型”或“高张力与酸血症并列为双主轴”。

---

### 7. 最终执行建议（`NEXT_ROUTE`）
1. **若优先零 APC 风险且追求最高首投命中率（推荐路线 1 · Track B）：** 首投 ***International Journal of Medical Informatics***（选择传统订阅模式免 APC，PubMed 近两年 48 篇 MIMIC/eICU 先例）→ 若未中转 ***Journal of Medical Internet Research*** 或 ***JMIR Medical Informatics***。
2. **若预算覆盖 OA 版面费且优先重症临床影响力（推荐路线 2 · Track A）：** 先以 1 轮快审有限试投 ***Critical Care***（或直接主力稳投 ***Journal of Intensive Care***）→ 若未中顺延 ***Annals of Medicine***（投稿前务必在 Clarivate Master Journal List 确认实时收录无 On Hold）。
3. **投稿前两周 3 件事：** ① 签收本次升级的旗舰图件与黑白投稿包；② 在门户及文末声明填入作者/ORCID/CITI/基金/COI；③ 同步最新 `public_release_v60` 至 GitHub Release 并生成 Zenodo DOI。
