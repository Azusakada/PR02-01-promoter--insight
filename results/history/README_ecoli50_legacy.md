# 50 bp 历史工作流

本页保留课程项目 M2/M3 版本的入口。当前项目默认使用 87 bp 工作流。

- [原始数组](../../data/raw_ecoli50/) · [清洗后数据与固定划分](../../data/01_Ecoli_strength/) · [50 bp 实验配置](../../experiments/configs/project_ecoli50_legacy.json)
- [中期报告](../reports/MIDTERM_REPORT_20261005.md) · [历史发布索引](../legacy50_current.json) · [归档说明](README.md)
- [CNN](../../models/CNN/) · [KNN](../../models/KNN/) · [Ridge/SVR](../../models/Ridge/) · [热力学基线](../../models/thermo/) · [中期分析](../../experiments/analysis_m2m3/)

在仓库根目录安装 `requirements.txt` 后，运行历史数据与结果核验。

```bash
python -m pr02 --config experiments/configs/project_ecoli50_legacy.json validate-data
python -m pr02 --config experiments/configs/project_ecoli50_legacy.json verify
```

历史版本的详细实验说明可查阅[整理前的 README](https://github.com/Azusakada/PR02-01-promoter--insight/blob/e20b97fc3eaf2a406376eb94f3dc680815f03e5a/README_ecoli50_legacy.md)。
