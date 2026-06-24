#import "@preview/ssrn-scribe:0.7.0": *

// if you do not want to use the integrated packages, you can comment out the following lines
#import "extra.typ": *
#show: great-theorems-init
#set text(12pt, font: "Noto Sans Mono CJK SC")

#set par(justify: true, first-line-indent: 2em)

#show heading: it => {
  it
  par()[#text()[#h(0.0em)]]
}

#show: paper.with(
  font: ("PT Serif", "SimHei"), // "Times New Roman"
  fontsize: 12pt, // 12pt
  maketitle: true, // whether to add new page for title
  title: [基于BRFSS 2015数据集的糖尿病预测模型构建与公共卫生决策支持研究], // title
  subtitle: "", // subtitle
  authors: (
    (
      name: "李岳霖",
      // affiliation: "Artos Institute",
      // email: "tung@artos.edu",
      // note: "123",
    ),
    (
      name: "李沐阳",
      // affiliation: "Artos Institute",
      // email: "tung@artos.edu",
      // note: "123",
    ),
    (
      name: "赖思颖",
    ),
    (
      name: "夏可珈",
    ),
    (
      name: "刘裕丰",
    ),
  ),
  date: "2025-05-03",
  abstract: [。],
  keywords: [
    二分类,
    逻辑回归,
    全链接神经网络,
    离散决策树,],
  // JEL: [G11, G12],
  // acknowledgments: "This paper is a work in progress. Please do not cite without permission.",
  // bibliography: bibliography("bib.bib", title: "References", style: "apa"),
)

// Your main content goes here

= Literature Review

糖尿病是一种常见的慢性疾病，目前在全球呈现出患者人数众多、发病率持续上升、并发症危害严重等现状，是美国最常见的慢性病之一，每年影响数百万美国人，给经济带来巨大的经济负担。早期诊断可以导致生活方式的改变和更有效的治疗，建立合理且正确的糖尿病风险预测模型对减轻社会经济负担，降低糖尿病发病率有着十分重要的意义。

本研究基于2015年美国行为风险因素监测系统（BRFSS）的$253,680$例平衡数据，通过构建融合深度学习与可解释性分析的新型预测框架，探究21项健康行为指标与糖尿病患病风险的关联。研究首先通过独立性检验筛选显著变量，并依次建立多元线性回归、逻辑回归和全连接神经网络，以及离散决策树进行对比分析。结果显示，神经网络模型在测试集上达到$86.55 %$的准确率（$A U C=0.8267$），显著优于传统线性方法（准确率$70.64 %$）与逻辑回归（准确率$86.60%$）。模型特征重要性分析表明，总体健康（GenHlth）、BMI、年龄和高血压（HighBP）为糖尿病预测的核心指标。本研究为优化基层糖尿病筛查工具提供了理论支持，并验证了深度学习在医学预测任务中的有效性，未来可通过改进模型结构与数据平衡策略进一步提升性能
