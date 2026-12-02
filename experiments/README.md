# 实验与报告

- [configs/](configs/) 保存实验配置与固定协议。默认项目配置位于 [`project_config.json`](../project_config.json)。
- [scripts/](scripts/) 保存结果检查及报告、答辩 PPT 的构建脚本。
- [tests/](tests/) 覆盖数据、模型接口和实验核验。
- [analysis_m2m3/](analysis_m2m3/) 保留 50 bp 阶段的分析工具与历史结果。

## 核验与重建报告

从仓库根目录运行。

```bash
python -m experiments.scripts.verify_course_report
python -m experiments.scripts.verify_robustness_controls
```

报告源文件见 [`results/reports/final/`](../results/reports/final/)。重建 Markdown 和 Word 的命令如下。

```bash
python -m pip install -r requirements_report.txt
python -m experiments.scripts.build_course_report
python -m experiments.scripts.build_course_docx
```

Word 使用思源黑体。重建后需重新渲染并检查页面，更新 `layout_review.json`，再运行 `python -m experiments.scripts.verify_course_report --record` 登记报告版本。

PPT 构建需提供 `@oai/artifact-tool` 的环境，设置 `PR02_NODE_MODULES`、`PR02_PRESENTATIONS_SKILL` 和 `PR02_RUNTIME_PYTHON` 后运行 `node experiments/scripts/build_defense_slides.mjs`。可用 `PR02_PPTX_OUTPUT` 指定输出文件。
