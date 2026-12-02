# PR02-01 启动子强度预测与关键位点归因

课程项目以 11,809 条 TSS 经核验的大肠杆菌 87 bp 序列为主数据，比较传统回归、CNN、冻结 DNA 表征和热力学基线，并用 591 条枯草杆菌记录进行跨物种对照。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [`data/`](data/) | 原始数据、版本化样本表、训练与验证划分及来源记录 |
| [`preprocessing/`](preprocessing/) | 数据校验、标签变换与字段约定 |
| [`models/`](models/) | CNN、KNN、Ridge/SVR 和热力学基线的独立实现 |
| [`experiments/`](experiments/) | 实验协议、验证与报告脚本、旧版分析、单元测试 |
| [`results/`](results/) | 结果索引、正式报告、答辩 PPT、已发布运行及历史交付 |
| [`pr02/`](pr02/) | 统一命令入口和实验编排，供 `python -m pr02` 调用 |

## 报告与结果

- [研究报告](results/reports/final/PR02-01_REPORT.md) · [Word 版](results/reports/final/PR02-01_REPORT.docx) · [答辩 PPT](results/reports/defense/PR02-01_DEFENSE.pptx)
- [补充稳健性实验](results/reports/ROBUSTNESS_CONTROLS.md) · [逐样本结果与核验记录](results/context87/robustness_v1/)
- [原始实验运行](results/runs/m4_complete_20261014_v1/) · [修订实验运行](results/runs/m4_refinement_20261014_v2/) · [历史 50 bp 版本](results/history/README_ecoli50_legacy.md)

共用验证集包含 1,768 条序列。指标在 log10 表达尺度计算，CNN 和消融结果为三个训练种子的均值。验证集参与选参，因此这些分数用于内部比较。

| 模型或表征 | 验证 R² | Spearman |
| --- | ---: | ---: |
| k-mer Ridge | 0.0842 | 0.2733 |
| 冻结 DNABERT-2 与 Ridge | 0.0659 | 0.2497 |
| CNN | 0.1160 | 0.3077 |
| k-mer 与 CNN 表征（A1） | 0.1174 | 0.3118 |
| A1 加入 DNA 表征（A2） | 0.1100 | 0.3043 |
| A2 加入归因区域特征（A3） | 0.1144 | 0.3094 |

补充实验的四组基因组区域划分中，A1 的 R² 为 0.081–0.130，四次都高于单独使用 k-mer 或 CNN。加入全部特征后的差值区间四次均跨过零。完整对照见[补充实验报告](results/reports/ROBUSTNESS_CONTROLS.md)。

## 安装与核验

在仓库根目录使用 Python 3.12。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pr02 validate-data
python -m pr02 m4 --stage verify
python -m pr02 m4-refine --stage verify
python -m experiments.scripts.verify_robustness_controls
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。核验读取已交付输入和模型文件，无需重新训练。[数据契约](preprocessing/contracts/CONTEXT87_V3.md) · [修订协议](experiments/configs/m4_refinement_v2.json) · [接口说明](preprocessing/contracts/M4_REFINEMENT_V2.md)

```bash
python -m unittest discover -s experiments/tests -v
python -m unittest discover -s models/CNN/tests -v
python -m unittest discover -s experiments/analysis_m2m3/tests -v
python preprocessing/contracts/scripts/test_contracts.py
```

报告重建需要 `requirements_report.txt` 中的依赖。详细入口见[实验说明](experiments/README.md)。已发布运行中的旧路径随原始清单保留，核验程序会解析到当前目录。新运行使用 `results/runs/` 下独立的子目录。
