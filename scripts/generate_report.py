#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the Experiment 1 report as a paper-style Word document."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "实验一报告.docx"


def load_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def set_run_font(run, size=10.5, bold=False, italic=False, name="宋体"):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def set_paragraph_format(p, first_line=True, align=None, space_after=0):
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    if first_line:
        pf.first_line_indent = Cm(0.74)
    if align is not None:
        p.alignment = align


def add_para(doc, text="", *, bold=False, italic=False, first_line=True, align=None, size=10.5):
    p = doc.add_paragraph()
    set_paragraph_format(p, first_line=first_line, align=align)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, italic=italic)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.style = f"Heading {level}"
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(6 if level == 1 else 3)
    pf.space_after = Pt(3)
    r = p.add_run(text)
    set_run_font(r, size=14 if level == 1 else 12, bold=True, name="黑体")
    return p


def add_keywords(doc, words):
    p = doc.add_paragraph()
    set_paragraph_format(p, first_line=False)
    r = p.add_run("关键词：")
    set_run_font(r, size=10.5, bold=True, name="黑体")
    r = p.add_run("；".join(words))
    set_run_font(r, size=10.5)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        shade_cell(cell, "D9EAF7")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                set_run_font(run, size=9, bold=True, name="黑体")
        if widths:
            cell.width = Cm(widths[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    set_run_font(run, size=9)
            if widths:
                cells[i].width = Cm(widths[i])
    doc.add_paragraph()
    return table


def add_placeholder(doc, caption, note):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(0)
    run = p.add_run(f"【截图占位：{caption}】")
    set_run_font(run, size=10.5, bold=True, name="黑体")
    run.font.color.rgb = RGBColor(192, 0, 0)

    box = doc.add_table(rows=1, cols=1)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = box.cell(0, 0)
    cell.text = note
    shade_cell(cell, "F7F7F7")
    for para in cell.paragraphs:
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in para.runs:
            set_run_font(run, size=10, italic=True)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    r = cap.add_run(caption)
    set_run_font(r, size=9, name="宋体")


def setup_document(doc):
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.18)
    section.right_margin = Cm(3.18)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)


def add_cover(doc):
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("模式识别与机器视觉实验报告")
    set_run_font(r, size=22, bold=True, name="黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("实验一：指纹图像预处理与识别系统设计")
    set_run_font(r, size=18, bold=True, name="黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("传统图像处理、细节点匹配与 Siamese CNN 验证实验")
    set_run_font(r, size=12, name="楷体")

    for _ in range(5):
        doc.add_paragraph()
    info = [
        "课程名称：模式识别与机器视觉",
        "学生姓名：________________",
        "学号：____________________",
        "班级：____________________",
        "完成日期：2026年6月",
    ]
    for item in info:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(item)
        set_run_font(r, size=12, name="宋体")
    doc.add_page_break()


def fmt(x):
    return f"{x:.4f}"


def main():
    norm = load_json("models/normalized_tiny/fingerprint_siamese.report.json")
    rect = load_json("models/rect_tiny/fingerprint_siamese_rect_tiny.report.json")
    soft = load_json("models/soft_mask_tiny/fingerprint_siamese_soft_mask_tiny.report.json")
    stats = load_json("data/manifests/normalized_pairs.stats.json")

    norm_best = max(norm["history"], key=lambda h: h["val_accuracy"])
    rect_best = max(rect["history"], key=lambda h: h["val_accuracy"])
    soft_best = max(soft["history"], key=lambda h: h["val_accuracy"])

    doc = Document()
    setup_document(doc)
    add_cover(doc)

    add_heading(doc, "摘要", 1)
    add_para(
        doc,
        "本报告围绕实验一“指纹图像预处理与特征提取”的要求，完成了一个从原始指纹图像读取、前景分割、ROI规范化、灰度增强、方向场估计、Gabor增强、二值化、骨架细化、细节点提取到指纹匹配判定的完整传统视觉流程。系统同时提供 Tkinter 图形界面，用于逐阶段观察处理效果和匹配证据，便于分析各算法环节对最终识别结果的影响。",
    )
    add_para(
        doc,
        "在传统流程基础上，本文进一步扩展了基于 Siamese CNN 的指纹验证路线。实验复用传统方法生成稳定的对齐 ROI，构造同类/异类指纹图像对，并对 normalized、deep_rect、deep_soft_mask 三种预处理策略进行对比。最新测试结果显示，normalized_tiny 在总体准确率和平衡指标上表现最佳，测试准确率为 90.95%，同类准确率为 90.00%，异类准确率为 91.43%；rect_tiny 的同类召回最高，达到 93.21%，更适合重视减少漏检的场景。",
    )
    add_para(
        doc,
        "实验表明，传统图像处理方法在可解释性、阶段可视化和细节特征分析方面具有优势；深度学习方法能够学习统一的同异类判别分数，减少手工阈值和匹配规则的取舍。两条路线并非互相替代，而是形成“传统方法提供稳定规范化输入，深度模型学习高维判别特征”的互补关系。",
    )
    add_keywords(doc, ["指纹识别", "图像预处理", "细节点", "Siamese CNN", "CLAHE", "ROI规范化"])
    doc.add_page_break()

    add_heading(doc, "1  实验目的", 1)
    for item in [
        "掌握指纹图像预处理、图像增强、二值化、细化及细节点提取的基本原理和实现方法。",
        "实现一套可运行、可视化、可分析的传统指纹识别流程，并输出各阶段中间结果。",
        "分析传统细节点匹配方法在ROI偏移、旋转、断裂、噪声和伪细节点条件下的局限性。",
        "扩展并验证基于 Siamese CNN 的深度学习指纹验证流程，比较不同预处理策略对模型性能的影响。",
    ]:
        add_para(doc, item)

    add_heading(doc, "2  系统总体设计", 1)
    add_heading(doc, "2.1  传统指纹识别流程", 2)
    add_para(
        doc,
        "传统流程以灰度指纹图像为输入，先通过块方差估计获得前景区域，再根据前景主方向和梯度能量完成ROI对齐。随后进行灰度归一化与CLAHE增强，估计局部方向场并进行Gabor滤波，最后通过自适应二值化和骨架细化得到单像素脊线结构，并基于交叉数法提取端点和分叉点。",
    )
    add_para(
        doc,
        "整体处理链路为：原始图像 -> 前景Mask -> ROI对齐 -> CLAHE增强 -> 方向场估计 -> Gabor增强 -> 自适应二值化 -> 骨架细化 -> 细节点提取 -> 匹配评分。",
        first_line=False,
    )
    add_placeholder(
        doc,
        "图1  传统指纹识别处理流程图",
        "请在此处插入流程图或仓库处理阶段截图，建议包含 original、mask、aligned ROI、CLAHE、orientation、Gabor、binary、skeleton、minutiae。",
    )

    add_heading(doc, "2.2  深度学习验证流程", 2)
    add_para(
        doc,
        "深度学习路线将指纹验证视为二分类问题：输入两枚指纹ROI，输出它们是否来自同一根手指的概率。系统按身份划分训练集、验证集和测试集，避免同一身份同时出现在多个划分中。网络采用共享权重的 Siamese CNN 提取两张图像的嵌入向量，再用向量差和逐元素乘积构造联合特征，经过MLP输出匹配概率。",
    )
    add_table(
        doc,
        ["模块", "输入", "输出", "说明"],
        [
            ["ROI导出", "原始指纹图像", "224x224训练图像", "复用传统对齐与增强流程"],
            ["样本构造", "身份标签", "同类/异类图像对", "正负样本比例为1:2"],
            ["模型训练", "图像对", "Siamese模型权重", "TinyBackbone，embedding维度128"],
            ["模型评估", "测试集图像对", "accuracy、same_acc、diff_acc等", "阈值由验证集选择"],
        ],
        widths=[2.6, 3.3, 3.3, 5.5],
    )

    add_heading(doc, "3  关键算法实现与问题改进", 1)
    add_heading(doc, "3.1  前景分割与ROI规范化", 2)
    add_para(
        doc,
        "前景分割使用16x16块方差衡量局部纹理强度，并结合Otsu阈值、分位数约束、形态学闭运算和连通域筛选得到稳定Mask。直接使用Otsu阈值容易丢失低对比度指纹边缘，因此实现中采用 threshold = max(otsu * 0.55, percentile(var, 30))，在自适应性和前景保留之间取得平衡。",
    )
    add_para(
        doc,
        "ROI规范化解决了同一手指不同采集图像位置差异过大的问题。系统根据前景区域估计主轴方向，将指纹旋转到统一方向，并裁剪填充到固定尺寸画布。这一步显著提升了后续方向场估计、细节点坐标比较和深度模型输入分布的一致性。",
    )

    add_heading(doc, "3.2  增强、二值化与细化", 2)
    add_para(
        doc,
        "灰度增强阶段使用Z-score归一化和CLAHE提升局部对比度。方向场估计基于Sobel梯度协方差，Gabor滤波按局部方向增强脊线纹理。实践中发现，直接对Gabor响应做二值化容易形成大片粘连区域，因此最终二值化更侧重使用CLAHE后的规范化ROI，并通过局部阈值和脊线占比反馈动态调整阈值。",
    )
    add_para(
        doc,
        "骨架细化使用形态学 skeletonize 得到单像素宽脊线，再用交叉数法提取细节点：CN=1判定为端点，CN=3判定为分叉点。为抑制边界截断、毛刺和短桥造成的伪细节点，系统加入边缘腐蚀、最小距离过滤和小连通域清理，使提取结果更加稳定。",
    )
    add_placeholder(
        doc,
        "图2  单张指纹图像的关键预处理阶段结果",
        "请在此处插入一组并排截图：原图、前景Mask、对齐ROI、CLAHE增强、二值图、骨架图、细节点图。",
    )

    add_heading(doc, "3.3  传统匹配策略", 2)
    add_para(
        doc,
        "传统匹配最初仅依赖细节点几何关系，容易受到ROI偏移、旋转、局部断裂和伪细节点影响。改进后系统加入局部结构描述子、RANSAC几何一致性验证、方向场相似度和脊线相关性，形成混合评分。方向场作为全局约束可以有效抑制纹型相似但身份不同的误接收，脊线相关性则提供轻量级的局部分布补充证据。",
    )
    add_para(
        doc,
        "系统提供 balanced 与 strict 两种匹配模式。balanced 更重视同指纹样本召回，适合课堂演示和观察流程；strict 更强调减少异指纹误接收，适合追求整体准确率和安全性的评估场景。",
    )
    add_placeholder(
        doc,
        "图3  传统细节点匹配可视化结果",
        "请在此处插入传统GUI或 run_traditional 输出的匹配图，建议标出匹配连线、最终得分、是否接受以及方向场/细节点/脊线相关性分项得分。",
    )

    add_heading(doc, "4  深度学习实验设计", 1)
    add_heading(doc, "4.1  数据集与样本划分", 2)
    add_para(
        doc,
        "深度学习实验主要使用 CrossMatch_Sample_DB 和 UareU_sample_DB，并按身份级别划分训练、验证和测试集合。身份标签规则对FVC/fingerprint_bitmaps使用“数据集子路径+文件名前缀”，对CrossMatch/UareU使用“数据集子路径+人员编号_手指编号”，避免不同数据集中的同名前缀被误认为同一手指。",
    )
    add_table(
        doc,
        ["划分", "正样本对", "负样本对", "身份数"],
        [
            ["训练集", stats["train_positive"], stats["train_negative"], stats["train_identities"]],
            ["验证集", stats["val_positive"], stats["val_negative"], stats["val_identities"]],
            ["测试集", stats["test_positive"], stats["test_negative"], stats["test_identities"]],
        ],
        widths=[3, 3, 3, 3],
    )

    add_heading(doc, "4.2  Siamese CNN模型", 2)
    add_para(
        doc,
        "模型使用两个共享权重的TinyBackbone分别提取输入指纹的128维L2归一化嵌入向量。TinyBackbone由四组Conv-BN-SiLU卷积块和池化层组成，最后通过全局平均池化和线性层得到嵌入。匹配头拼接 |emb_a - emb_b| 与 emb_a * emb_b，经MLP输出logit，使用BCEWithLogitsLoss训练。",
    )
    add_para(
        doc,
        "训练采用 AdamW 优化器，学习率1e-3，weight_decay为1e-4，batch size为32。训练集使用随机平移、亮度抖动和随机遮挡增强；验证阶段根据 accuracy、same_accuracy、different_accuracy、precision 和 F1 选择阈值。",
    )

    add_heading(doc, "4.3  三种ROI预处理方案", 2)
    add_table(
        doc,
        ["方案", "处理方式", "主要特点"],
        [
            ["normalized", "对齐ROI后做Z-score归一化与CLAHE", "保留完整对齐图像，边界伪影少，综合泛化最好"],
            ["deep_rect", "前景矩形ROI裁剪后做CLAHE", "同类召回最高，漏检少，但异类误接收略多"],
            ["deep_soft_mask", "在矩形ROI基础上加入高斯软掩码", "显式弱化背景，验证集表现好，但可能引入边界过渡伪影"],
        ],
        widths=[2.7, 5.3, 6.6],
    )
    add_placeholder(
        doc,
        "图4  三种ROI预处理策略效果对比",
        "请在此处插入同一指纹的 normalized、deep_rect、deep_soft_mask 三种输入图像，便于说明边界、背景与纹理差异。",
    )

    add_heading(doc, "5  实验结果与分析", 1)
    add_heading(doc, "5.1  验证集收敛情况", 2)
    add_table(
        doc,
        ["指标", "normalized_tiny", "rect_tiny", "soft_mask_tiny"],
        [
            ["最佳验证轮次", f"Epoch {norm_best['epoch']}", f"Epoch {rect_best['epoch']}", f"Epoch {soft_best['epoch']}"],
            ["最佳验证准确率", fmt(norm_best["val_accuracy"]), fmt(rect_best["val_accuracy"]), fmt(soft_best["val_accuracy"])],
            ["验证同类准确率", fmt(norm_best["val_same_accuracy"]), fmt(rect_best["val_same_accuracy"]), fmt(soft_best["val_same_accuracy"])],
            ["验证异类准确率", fmt(norm_best["val_different_accuracy"]), fmt(rect_best["val_different_accuracy"]), fmt(soft_best["val_different_accuracy"])],
            ["阈值", fmt(norm_best["val_threshold"]), fmt(rect_best["val_threshold"]), fmt(soft_best["val_threshold"])],
        ],
        widths=[3.2, 3.4, 3.4, 3.4],
    )
    add_para(
        doc,
        "验证集结果显示，rect_tiny 和 soft_mask_tiny 在早期收敛速度更快，分别在第3轮和第4轮达到较高验证准确率；normalized_tiny收敛较慢，但测试集泛化更稳定。这说明复杂ROI策略能够帮助模型更快找到同类相似性，但也可能引入边界或裁剪模式，使异类区分能力受到影响。",
    )
    add_placeholder(
        doc,
        "图5  三种模型训练与验证曲线",
        "请在此处插入训练loss、验证accuracy或same/diff accuracy曲线截图，可从训练日志或 report.json 绘制。",
    )

    add_heading(doc, "5.2  测试集性能对比", 2)
    add_table(
        doc,
        ["指标", "normalized_tiny", "rect_tiny", "soft_mask_tiny"],
        [
            ["Accuracy", fmt(norm["test_metrics"]["accuracy"]), fmt(rect["test_metrics"]["accuracy"]), fmt(soft["test_metrics"]["accuracy"])],
            ["Same Acc", fmt(norm["test_metrics"]["same_accuracy"]), fmt(rect["test_metrics"]["same_accuracy"]), fmt(soft["test_metrics"]["same_accuracy"])],
            ["Diff Acc", fmt(norm["test_metrics"]["different_accuracy"]), fmt(rect["test_metrics"]["different_accuracy"]), fmt(soft["test_metrics"]["different_accuracy"])],
            ["Precision", fmt(norm["test_metrics"]["precision"]), fmt(rect["test_metrics"]["precision"]), fmt(soft["test_metrics"]["precision"])],
            ["F1 Score", fmt(norm["test_metrics"]["f1"]), fmt(rect["test_metrics"]["f1"]), fmt(soft["test_metrics"]["f1"])],
            ["TP / FP / TN / FN", f"{norm['test_metrics']['tp']} / {norm['test_metrics']['fp']} / {norm['test_metrics']['tn']} / {norm['test_metrics']['fn']}", f"{rect['test_metrics']['tp']} / {rect['test_metrics']['fp']} / {rect['test_metrics']['tn']} / {rect['test_metrics']['fn']}", f"{soft['test_metrics']['tp']} / {soft['test_metrics']['fp']} / {soft['test_metrics']['tn']} / {soft['test_metrics']['fn']}"],
        ],
        widths=[3.0, 3.7, 3.7, 3.7],
    )
    add_para(
        doc,
        "从总体准确率看，normalized_tiny 以90.95%取得最佳结果，同时异类正确拒绝率最高，误接收数最低（FP=192）。这说明保留完整对齐图像并做简单归一化，能够减少人为ROI边界对CNN的干扰，使模型更多关注真实脊线纹理。rect_tiny的F1分数最高且同类准确率达到93.21%，漏检数最低（FN=76），适合强调合法用户不被拒绝的场景。soft_mask_tiny在验证集上表现较好，但测试集上异类准确率下降，推测与软掩码边界过渡带引入的模式有关。",
    )

    add_heading(doc, "5.3  传统方法与深度方法的互补性", 2)
    add_para(
        doc,
        "传统算法的优势是过程透明、可解释性强，每一个阶段都能输出图像证据，适合分析问题来源，例如前景分割失败、二值化粘连、骨架毛刺和伪细节点。缺点是阈值和规则较多，balanced与strict之间需要取舍，且对图像质量和局部形变敏感。",
    )
    add_para(
        doc,
        "深度学习方法的优势是能学习统一的同异类判别分数，减少手工匹配规则的复杂性。实验也表明，深度模型并不排斥传统处理，稳定的ROI对齐和合理的增强仍然是高质量输入的重要来源。因此，本实验最终形成了“传统预处理 + 深度验证”的组合路线。",
    )
    add_placeholder(
        doc,
        "图6  深度学习GUI匹配结果截图",
        "请在此处插入 gui_deep.py 运行界面截图，建议展示两个输入ROI、same probability、阈值、判定结果和当前模型模式。",
    )

    add_heading(doc, "6  GUI交互演示系统", 1)
    add_para(
        doc,
        "项目实现了两个GUI程序。传统GUI支持加载数据集、选择指纹、查看各阶段预处理结果、展示细节点和匹配证据；深度GUI支持 normalized、rect、soft_mask 三种模式切换，自动加载对应模型和阈值，并实时输出Siamese匹配概率。",
    )
    add_placeholder(
        doc,
        "图7  传统GUI与深度GUI界面对比",
        "请在此处插入两张GUI截图，左侧建议为传统预处理阶段展示，右侧建议为深度学习匹配结果展示。",
    )

    add_heading(doc, "7  总结与展望", 1)
    add_para(
        doc,
        "本实验完成了指纹图像预处理、细节点提取、传统匹配和深度学习验证的完整实现。传统流程方面，系统解决了前景阈值过激、ROI不稳定、二值化粘连、骨架伪细节点和单一细节点匹配不稳等问题；深度学习方面，系统完成了样本对构造、Siamese CNN训练、三种ROI策略对比和GUI演示。",
    )
    add_para(
        doc,
        "从实验结果看，normalized_tiny 在总体准确率和平衡性上最优，rect_tiny 在同类召回上最优。该结果提示：对CNN而言，过强的人工前景裁剪未必总是有利，简单、稳定、信息保留充分的预处理可能带来更好的泛化。后续可继续尝试 normalized 与 rect 的集成、ResNet18骨干网络、Contrastive/Triplet Loss、注意力机制以及更多跨传感器数据集验证。",
    )

    add_heading(doc, "参考文献", 1)
    refs = [
        "Maltoni D, Maio D, Jain A K, Prabhakar S. Handbook of Fingerprint Recognition[M]. 2nd ed. Springer, 2009.",
        "Hong L, Wan Y, Jain A. Fingerprint image enhancement: algorithm and performance evaluation[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1998, 20(8): 777-789.",
        "Bromley J, Guyon I, LeCun Y, Sackinger E, Shah R. Signature verification using a Siamese time delay neural network[C]. NIPS, 1994: 737-744.",
        "Koch G, Zemel R, Salakhutdinov R. Siamese neural networks for one-shot image recognition[C]. ICML Deep Learning Workshop, 2015.",
        "Pizer S M, Amburn E P, Austin J D, et al. Adaptive histogram equalization and its variations[J]. Computer Vision, Graphics, and Image Processing, 1987, 39(3): 355-368.",
        "Zuiderveld K. Contrast limited adaptive histogram equalization[M]//Graphics Gems IV. Academic Press, 1994: 474-485.",
        "Zhang T Y, Suen C Y. A fast parallel algorithm for thinning digital patterns[J]. Communications of the ACM, 1984, 27(3): 236-239.",
    ]
    for i, ref in enumerate(refs, 1):
        add_para(doc, f"[{i}] {ref}", first_line=False)

    doc.save(REPORT_PATH)
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
