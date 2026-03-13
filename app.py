"""
多面手中文词法分析 Web 应用

项目说明：
- 使用 Streamlit 构建，适合课堂作业展示
- 集成中文文本规范化、中文分词、词性标注、多分词算法对比
- 所有核心逻辑集中在单文件 app.py，方便学生阅读与提交

运行方式：
1. 安装依赖：pip install -r requirements.txt
2. 启动应用：streamlit run app.py

补充说明：
- requirements.txt 已包含 pkuseg / thulac，多算法对比模块可直接启用
- 若个别环境安装失败，应用仍会优雅降级，不影响其余模块使用
"""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import jieba
import jieba.posseg as pseg
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="多面手中文词法分析",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# 内置少量中文停用词，避免额外文件依赖
STOPWORDS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "我",
    "也",
    "就",
    "都",
    "而",
    "及",
    "与",
    "着",
    "或",
    "一个",
    "没有",
    "我们",
    "你",
    "你们",
    "他们",
    "她们",
    "它们",
    "这",
    "那",
    "这些",
    "那些",
    "被",
    "把",
    "给",
    "向",
    "对",
    "并",
    "并且",
    "如果",
    "因为",
    "所以",
    "但是",
    "然而",
    "然后",
    "以及",
    "已经",
    "正在",
    "可以",
    "需要",
    "通过",
    "进行",
    "一个",
    "一种",
    "一些",
    "一下",
    "一下子",
    "这个",
    "那个",
    "其实",
    "非常",
    "比较",
    "可能",
    "其中",
    "对于",
    "关于",
    "由于",
    "按照",
    "根据",
    "如果",
    "比如",
    "例如",
    "就是",
    "还是",
    "的话",
    "的话",
    "呢",
    "吗",
    "吧",
    "呀",
    "啊",
    "哦",
    "哇",
}


EXAMPLE_CASES: Dict[str, Dict[str, str]] = {
    "新闻文本": {
        "description": "适合观察新闻语体中的机构名、时间词和政策类表达。",
        "text": (
            "记者今天从市教育局获悉，2026年春季学期，上海多所学校将继续推进人工智能课程进课堂。"
            "相关负责人表示，学校将结合项目式学习，引导学生理解算法、数据与现实场景之间的关系。"
        ),
    },
    "日常叙述": {
        "description": "适合观察口语化叙述中的时间顺序和动作词。",
        "text": (
            "昨天下午我和同学一起去图书馆复习，路上先买了面包和热牛奶。"
            "到了晚上，我们又讨论了自然语言处理作业，直到九点才回宿舍。"
        ),
    },
    "书面说明": {
        "description": "适合观察说明文中的流程词、功能词和术语词。",
        "text": (
            "请在提交作业前完成以下步骤：先对原始文本进行规范化处理，"
            "再执行中文分词与词性标注，最后对不同算法的输出结果进行比较分析。"
        ),
    },
    "歧义句": {
        "description": "适合演示中文切分歧义现象，推荐用于算法对比。",
        "text": "南京市长江大桥。研究生命起源。乒乓球拍卖完了。",
    },
    "含繁体/全角/特殊符号文本": {
        "description": "适合展示全角转半角、特殊符号清理和简繁转换。",
        "text": (
            "【課程公告】　本學期的ＮＬＰ作業將於３／２０截止！！！\n"
            "請同學們儘早完成：中文分詞、詞性標註、結果整理……\n"
            "若有問題，歡迎寄信至 teacher@example.com ★ 謝謝～"
        ),
    },
}


POS_EXPLANATIONS = {
    "n": "普通名词",
    "nr": "人名",
    "ns": "地名",
    "nt": "机构团体名",
    "nz": "其他专名",
    "vn": "名动词",
    "v": "动词",
    "vd": "副动词",
    "vn": "名动词",
    "a": "形容词",
    "ad": "副形词",
    "an": "名形词",
    "d": "副词",
    "m": "数词",
    "q": "量词",
    "r": "代词",
    "p": "介词",
    "c": "连词",
    "u": "助词",
    "xc": "其他虚词",
    "w": "标点符号",
    "eng": "英文",
    "x": "字符串/未知成分",
    "t": "时间词",
    "s": "处所词",
    "f": "方位词",
    "i": "成语",
    "j": "简称略语",
    "l": "习用语",
    "b": "区别词",
    "z": "状态词",
}


def inject_css() -> None:
    """注入页面样式，尽量用少量 CSS 提升展示效果。"""
    st.markdown(
        """
        <style>
        :root {
            --bg-1: #06131a;
            --bg-2: #0f172a;
            --panel: rgba(255, 255, 255, 0.82);
            --panel-strong: rgba(255, 255, 255, 0.94);
            --stroke: rgba(148, 163, 184, 0.28);
            --text-main: #e2e8f0;
            --text-dark: #0f172a;
            --text-soft: #475569;
            --cyan: #22d3ee;
            --blue: #38bdf8;
            --teal: #2dd4bf;
            --amber: #fbbf24;
            --rose: #fb7185;
        }
        .stApp {
            background:
                radial-gradient(circle at 15% 10%, rgba(34, 211, 238, 0.16), transparent 20%),
                radial-gradient(circle at 85% 18%, rgba(59, 130, 246, 0.18), transparent 24%),
                radial-gradient(circle at 50% 100%, rgba(45, 212, 191, 0.12), transparent 36%),
                linear-gradient(140deg, #07111c 0%, #0b1d30 42%, #081827 100%);
        }
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background:
                linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px),
                linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px);
            background-size: 28px 28px;
            mask-image: linear-gradient(180deg, rgba(0,0,0,0.6), transparent 88%);
            z-index: 0;
        }
        .stApp::after {
            content: "";
            position: fixed;
            width: 560px;
            height: 560px;
            right: -180px;
            top: -120px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(56,189,248,0.22) 0%, rgba(56,189,248,0.04) 48%, transparent 72%);
            filter: blur(18px);
            pointer-events: none;
            z-index: 0;
            animation: floatGlow 9s ease-in-out infinite;
        }
        @keyframes floatGlow {
            0%, 100% { transform: translateY(0px) scale(1); }
            50% { transform: translateY(24px) scale(1.06); }
        }
        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 3rem;
            position: relative;
            z-index: 1;
        }
        html, body, [class*="css"] {
            font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
            color: var(--text-main);
        }
        .hero-box {
            position: relative;
            overflow: hidden;
            background:
                linear-gradient(135deg, rgba(8, 145, 178, 0.86) 0%, rgba(37, 99, 235, 0.82) 45%, rgba(15, 23, 42, 0.92) 100%);
            color: #ffffff;
            padding: 1.7rem 1.85rem;
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 28px;
            box-shadow:
                0 22px 60px rgba(8, 47, 73, 0.34),
                inset 0 1px 0 rgba(255,255,255,0.14);
            margin-bottom: 1.15rem;
            backdrop-filter: blur(12px);
        }
        .hero-box::before {
            content: "";
            position: absolute;
            width: 340px;
            height: 340px;
            top: -140px;
            right: -80px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,0.24) 0%, rgba(255,255,255,0.04) 55%, transparent 70%);
            filter: blur(2px);
        }
        .hero-box::after {
            content: "";
            position: absolute;
            inset: auto auto -55px -55px;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(45,212,191,0.26) 0%, transparent 65%);
            filter: blur(6px);
        }
        .hero-title {
            position: relative;
            font-size: 2.18rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.5rem;
            text-shadow: 0 8px 30px rgba(15, 23, 42, 0.24);
        }
        .hero-subtitle {
            position: relative;
            max-width: 760px;
            font-size: 1rem;
            line-height: 1.9;
            color: rgba(255,255,255,0.9);
        }
        .hero-badge-row {
            position: relative;
            display: flex;
            flex-wrap: wrap;
            gap: 0.7rem;
            margin: 1rem 0 1.2rem 0;
        }
        .hero-badge {
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.15);
            color: #f8fafc;
            font-size: 0.88rem;
            backdrop-filter: blur(10px);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.08);
        }
        .hero-mini-grid {
            position: relative;
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
        }
        .hero-mini-card {
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            backdrop-filter: blur(14px);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.08);
        }
        .hero-mini-label {
            font-size: 0.82rem;
            color: rgba(255,255,255,0.72);
            margin-bottom: 0.28rem;
        }
        .hero-mini-value {
            font-size: 1.1rem;
            color: #ffffff;
            font-weight: 700;
        }
        .soft-card {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.94) 0%, rgba(247, 250, 252, 0.9) 100%);
            border: 1px solid rgba(255, 255, 255, 0.55);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            box-shadow:
                0 18px 38px rgba(15, 23, 42, 0.10),
                inset 0 1px 0 rgba(255,255,255,0.75);
            backdrop-filter: blur(10px);
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.85rem 0 1.2rem 0;
        }
        .metric-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(180deg, rgba(255,255,255,0.94) 0%, rgba(241,245,249,0.9) 100%);
            border: 1px solid rgba(255,255,255,0.58);
            border-radius: 20px;
            padding: 1rem 1.08rem;
            box-shadow:
                0 18px 34px rgba(15, 23, 42, 0.10),
                inset 0 1px 0 rgba(255,255,255,0.8);
            backdrop-filter: blur(10px);
        }
        .metric-card::before {
            content: "";
            position: absolute;
            inset: 0 auto 0 0;
            width: 4px;
            background: linear-gradient(180deg, var(--cyan), var(--blue));
            box-shadow: 0 0 24px rgba(56,189,248,0.35);
        }
        .metric-label {
            color: #64748b;
            font-size: 0.9rem;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            color: #020617;
            font-size: 1.72rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .metric-note {
            color: #475569;
            font-size: 0.85rem;
        }
        .tip-title {
            font-size: 1rem;
            font-weight: 700;
            color: var(--text-dark);
            margin-bottom: 0.35rem;
        }
        .tip-text {
            color: var(--text-soft);
            line-height: 1.8;
            font-size: 0.93rem;
        }
        .section-head {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            margin: 0.35rem 0 1rem 0;
        }
        .section-kicker {
            display: inline-block;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            background: rgba(34, 211, 238, 0.12);
            color: #0891b2;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }
        .section-title {
            margin: 0;
            color: #f8fafc;
            font-size: 1.3rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .section-desc {
            margin-top: 0.28rem;
            color: rgba(226, 232, 240, 0.78);
            line-height: 1.8;
            font-size: 0.93rem;
            max-width: 720px;
        }
        .text-block {
            background: linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(248,250,252,0.95) 100%);
            border: 1px solid rgba(255,255,255,0.62);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            white-space: pre-wrap;
            line-height: 1.85;
            min-height: 140px;
            color: #0f172a;
            box-shadow:
                0 16px 30px rgba(15, 23, 42, 0.08),
                inset 0 1px 0 rgba(255,255,255,0.88);
            backdrop-filter: blur(8px);
        }
        .step-item {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            background: linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(248,250,252,0.94) 100%);
            border: 1px solid rgba(255,255,255,0.62);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 14px 26px rgba(15, 23, 42, 0.08);
        }
        .step-title {
            color: #020617;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .step-desc {
            color: #475569;
            line-height: 1.7;
            font-size: 0.92rem;
        }
        .step-badge {
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            font-size: 0.78rem;
            white-space: nowrap;
            margin-top: 0.05rem;
        }
        .badge-done {
            background: rgba(14, 165, 233, 0.13);
            color: #0369a1;
        }
        .badge-skip {
            background: rgba(148, 163, 184, 0.14);
            color: #475569;
        }
        .token-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
        }
        .pos-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.75rem;
            border-radius: 999px;
            font-size: 0.95rem;
            font-weight: 600;
            border: 1px solid rgba(255,255,255,0.5);
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
        }
        .pos-chip small {
            opacity: 0.9;
            font-weight: 700;
        }
        .pos-noun {
            background: rgba(239, 68, 68, 0.12);
            color: #b91c1c;
        }
        .pos-verb {
            background: rgba(37, 99, 235, 0.12);
            color: #1d4ed8;
        }
        .pos-adj {
            background: rgba(22, 163, 74, 0.12);
            color: #15803d;
        }
        .pos-other {
            background: rgba(148, 163, 184, 0.16);
            color: #475569;
        }
        .empty-state {
            background: linear-gradient(180deg, rgba(248, 250, 252, 0.96) 0%, rgba(241, 245, 249, 0.93) 100%);
            border: 1px dashed rgba(148, 163, 184, 0.55);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            color: #475569;
            line-height: 1.75;
            box-shadow: 0 14px 28px rgba(15, 23, 42, 0.06);
        }
        .algo-result {
            position: relative;
            overflow: hidden;
            background: linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(241,245,249,0.93) 100%);
            border: 1px solid rgba(255,255,255,0.6);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            box-shadow: 0 18px 34px rgba(15, 23, 42, 0.10);
            margin-bottom: 0.9rem;
        }
        .algo-result::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: 22px;
            padding: 1px;
            background: linear-gradient(135deg, rgba(34,211,238,0.7), rgba(59,130,246,0.35), rgba(255,255,255,0.12));
            -webkit-mask:
                linear-gradient(#fff 0 0) content-box,
                linear-gradient(#fff 0 0);
            -webkit-mask-composite: xor;
            mask-composite: exclude;
            pointer-events: none;
        }
        .algo-title {
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
            color: #020617;
        }
        .algo-meta {
            color: #475569;
            font-size: 0.92rem;
            line-height: 1.8;
            margin-bottom: 0.65rem;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(241,245,249,0.93) 100%);
            border: 1px solid rgba(255,255,255,0.56);
            border-radius: 20px;
            padding: 0.9rem 1rem;
            box-shadow: 0 14px 28px rgba(15, 23, 42, 0.08);
        }
        [data-testid="stMetricLabel"] {
            color: #64748b;
        }
        [data-testid="stMetricValue"] {
            color: #020617;
        }
        .stButton > button {
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.42);
            height: 2.8rem;
            font-weight: 600;
            color: #e2e8f0;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.82) 0%, rgba(15, 118, 110, 0.72) 100%);
            box-shadow: 0 14px 28px rgba(8, 47, 73, 0.18);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 18px 34px rgba(8, 47, 73, 0.24);
        }
        .stDownloadButton > button {
            border-radius: 16px;
            height: 2.8rem;
            font-weight: 600;
            border: 1px solid rgba(255,255,255,0.42);
            color: #e2e8f0;
            background: linear-gradient(135deg, rgba(12, 74, 110, 0.82) 0%, rgba(37, 99, 235, 0.76) 100%);
            box-shadow: 0 14px 28px rgba(15, 23, 42, 0.16);
        }
        div[data-testid="stTextArea"] textarea {
            border-radius: 22px;
            background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(248,250,252,0.95) 100%);
            line-height: 1.8;
            min-height: 180px;
            border: 1px solid rgba(255,255,255,0.58);
            box-shadow: 0 18px 32px rgba(15, 23, 42, 0.10);
            color: #020617;
        }
        div[data-testid="stSelectbox"] > div,
        div[data-testid="stNumberInput"] > div,
        div[data-testid="stSlider"] {
            border-radius: 18px;
            color: #e2e8f0;
        }
        div[data-testid="stTabs"] {
            margin-top: 0.5rem;
        }
        div[data-testid="stTabs"] button {
            border-radius: 999px;
            padding: 0.5rem 1rem;
            color: rgba(226,232,240,0.78);
            border: 1px solid rgba(255,255,255,0.08);
            background: rgba(15,23,42,0.38);
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            background: linear-gradient(135deg, rgba(34,211,238,0.18) 0%, rgba(59,130,246,0.22) 100%);
            color: #f8fafc;
            border: 1px solid rgba(56,189,248,0.3);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 12px 24px rgba(15,23,42,0.16);
        }
        [data-testid="stDataFrame"] {
            background: rgba(255,255,255,0.96);
            border-radius: 20px;
            padding: 0.25rem;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.08);
        }
        [data-testid="stMarkdownContainer"] code {
            color: #e879f9;
        }
        .stAlert {
            border-radius: 18px;
            border: 1px solid rgba(255,255,255,0.18);
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.14);
        }
        @media (max-width: 900px) {
            .metric-grid,
            .hero-mini-grid {
                grid-template-columns: 1fr 1fr;
            }
        }
        @media (max-width: 640px) {
            .metric-grid,
            .hero-mini-grid {
                grid-template-columns: 1fr;
            }
            .hero-title {
                font-size: 1.7rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def rerun_app() -> None:
    """兼容不同版本 Streamlit 的 rerun 调用。"""
    rerun_fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if rerun_fn:
        rerun_fn()


def init_session_state() -> None:
    """初始化页面状态。"""
    st.session_state.setdefault("selected_case", "新闻文本")
    st.session_state.setdefault("input_text", "")
    st.session_state.setdefault("analysis_requested", False)
    st.session_state.setdefault("remove_stopwords", False)
    st.session_state.setdefault("min_len", 1)

    # 供页面后部按钮写入，再在顶部安全地同步到输入框
    pending_text = st.session_state.pop("pending_input_text", None)
    if pending_text is not None:
        st.session_state["input_text"] = pending_text


def render_hero() -> None:
    """渲染页面标题与副标题。"""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">多面手中文词法分析 Web 应用</div>
            <div class="hero-subtitle">
                把中文文本规范化、分词、词性标注与多算法对比放进同一个互动页面，
                适合课堂演示“计算机如何理解中文文本”。
            </div>
            <div class="hero-badge-row">
                <span class="hero-badge">文本规范化</span>
                <span class="hero-badge">中文分词</span>
                <span class="hero-badge">词性标注</span>
                <span class="hero-badge">多算法对比</span>
                <span class="hero-badge">课堂展示友好</span>
            </div>
            <div class="hero-mini-grid">
                <div class="hero-mini-card">
                    <div class="hero-mini-label">展示重点</div>
                    <div class="hero-mini-value">从原始文本到结构化结果</div>
                </div>
                <div class="hero-mini-card">
                    <div class="hero-mini-label">技术路线</div>
                    <div class="hero-mini-value">Python + Streamlit 单文件实现</div>
                </div>
                <div class="hero-mini-card">
                    <div class="hero-mini-label">课堂亮点</div>
                    <div class="hero-mini-value">同屏观察“不同算法如何切词”</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_soft_card(title: str, content: str) -> None:
    """渲染简单说明卡片。"""
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="tip-title">{html.escape(title)}</div>
            <div class="tip-text">{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(kicker: str, title: str, description: str) -> None:
    """渲染分区标题。"""
    st.markdown(
        f"""
        <div class="section-head">
            <div>
                <div class="section-kicker">{html.escape(kicker)}</div>
                <div class="section-title">{html.escape(title)}</div>
                <div class="section-desc">{html.escape(description)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(items: List[Tuple[str, str, str]]) -> None:
    """渲染顶部摘要指标卡。"""
    cards_html = "".join(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-note">{html.escape(note)}</div>
        </div>
        """
        for label, value, note in items
    )
    st.markdown(f'<div class="metric-grid">{cards_html}</div>', unsafe_allow_html=True)


def render_text_block(title: str, text: str) -> None:
    """渲染带标题的文本卡片。"""
    st.markdown(f"#### {title}")
    st.markdown(
        f'<div class="text-block">{html.escape(text or "（空）")}</div>',
        unsafe_allow_html=True,
    )


def render_step_list(steps: List[Dict[str, str]]) -> None:
    """渲染规范化步骤说明。"""
    items_html = ""
    for step in steps:
        badge_class = "badge-done" if step["changed"] == "是" else "badge-skip"
        badge_text = "已处理" if step["changed"] == "是" else "无明显变化"
        items_html += f"""
        <div class="step-item">
            <div>
                <div class="step-title">{html.escape(step["name"])}</div>
                <div class="step-desc">{html.escape(step["description"])}</div>
            </div>
            <div class="step-badge {badge_class}">{badge_text}</div>
        </div>
        """
    st.markdown(items_html, unsafe_allow_html=True)


def get_pos_category(flag: str) -> str:
    """把词性标签归并到展示用的大类。"""
    if flag.startswith("n"):
        return "noun"
    if flag.startswith("v"):
        return "verb"
    if flag.startswith("a"):
        return "adj"
    return "other"


def explain_pos(flag: str) -> str:
    """返回词性标签的中文说明。"""
    if flag in POS_EXPLANATIONS:
        return POS_EXPLANATIONS[flag]
    if flag.startswith("n"):
        return "名词类"
    if flag.startswith("v"):
        return "动词类"
    if flag.startswith("a"):
        return "形容词类"
    if flag.startswith("r"):
        return "代词类"
    if flag.startswith("d"):
        return "副词类"
    if flag.startswith("p"):
        return "介词类"
    if flag.startswith("u"):
        return "助词类"
    return "其他/未细分词性"


def render_pos_tokens(records: List[Dict[str, str]]) -> None:
    """彩色展示词性标注结果。"""
    if not records:
        st.markdown(
            '<div class="empty-state">当前文本没有可展示的词性结果。</div>',
            unsafe_allow_html=True,
        )
        return

    class_map = {
        "noun": "pos-noun",
        "verb": "pos-verb",
        "adj": "pos-adj",
        "other": "pos-other",
    }
    chips_html = "".join(
        f'<span class="pos-chip {class_map[get_pos_category(item["词性标签"])]}">'
        f'{html.escape(item["词语"])}<small>{html.escape(item["词性标签"])}</small></span>'
        for item in records
    )
    st.markdown(f'<div class="token-wrap">{chips_html}</div>', unsafe_allow_html=True)


def to_half_width(text: str) -> str:
    """全角转半角。"""
    converted = []
    for char in text:
        code = ord(char)
        if code == 12288:
            converted.append(" ")
        elif 65281 <= code <= 65374:
            converted.append(chr(code - 65248))
        else:
            converted.append(char)
    return "".join(converted)


def clean_extra_whitespace(text: str) -> str:
    """清理多余空白，同时尽量保留段落边界。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ").replace("\xa0", " ")
    lines = []
    for line in text.split("\n"):
        normalized_line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if normalized_line:
            lines.append(normalized_line)
    return "\n".join(lines)


def unify_punctuation(text: str) -> str:
    """统一中英文标点表现，输出尽量一致的标准半角符号。"""
    punctuation_map = {
        "，": ",",
        "。": ".",
        "、": ",",
        "；": ";",
        "：": ":",
        "！": "!",
        "？": "?",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "《": "<",
        "》": ">",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "「": '"',
        "」": '"',
        "『": "'",
        "』": "'",
        "—": "-",
        "–": "-",
        "―": "-",
        "…": "...",
        "～": "~",
        "·": ".",
    }
    for src, target in punctuation_map.items():
        text = text.replace(src, target)

    text = re.sub(r"([,;:!?~])\1+", r"\1", text)
    text = re.sub(r"\.{4,}", "...", text)
    text = re.sub(r"-{2,}", "-", text)
    return text


@st.cache_resource(show_spinner=False)
def get_opencc_converter() -> Tuple[Optional[object], str]:
    """惰性加载 OpenCC；不可用时返回 None，方便优雅降级。"""
    try:
        from opencc import OpenCC  # type: ignore

        return OpenCC("t2s"), "OpenCC 可用，已启用繁体转简体。"
    except ModuleNotFoundError:
        return (
            None,
            "当前环境未安装 OpenCC，系统已自动跳过简繁转换，但其余分析功能不受影响。"
            "如需启用该功能，可执行：pip install -r requirements.txt",
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"OpenCC 不可用，已跳过简繁转换：{exc}"


def normalize_text(text: str) -> Tuple[str, List[Dict[str, str]], str]:
    """
    执行文本规范化。

    返回：
    - 规范化后的文本
    - 步骤说明列表
    - OpenCC 状态说明
    """
    steps: List[Dict[str, str]] = []
    current = text or ""

    before = current
    current = clean_extra_whitespace(current)
    steps.append(
        {
            "name": "去除多余空白",
            "description": "清理多余空格、制表符和空行，并保留基本段落结构。",
            "changed": "是" if before != current else "否",
        }
    )

    before = current
    current = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", current)
    current = re.sub(r"[★☆◆◇■□●○◎▲△▼▽※→←↑↓♠♥♦♣♪♫✓✔✗✘]", " ", current)
    current = clean_extra_whitespace(current)
    steps.append(
        {
            "name": "常见特殊符号清理",
            "description": "移除零宽字符、装饰性符号与常见噪声符号。",
            "changed": "是" if before != current else "否",
        }
    )

    before = current
    current = to_half_width(current)
    steps.append(
        {
            "name": "全角转半角",
            "description": "把全角英数和符号统一为半角，便于后续处理。",
            "changed": "是" if before != current else "否",
        }
    )

    before = current
    current = unify_punctuation(current)
    steps.append(
        {
            "name": "标点统一",
            "description": "将常见中文标点与变体统一为较稳定的半角表现形式。",
            "changed": "是" if before != current else "否",
        }
    )

    converter, cc_status = get_opencc_converter()
    before = current
    if converter is not None:
        try:
            current = converter.convert(current)
        except Exception as exc:  # noqa: BLE001
            cc_status = f"OpenCC 转换失败，已保留当前文本：{exc}"
    steps.append(
        {
            "name": "简繁转换",
            "description": "优先使用 OpenCC 将繁体转换为简体；不可用时自动保留原文本。",
            "changed": "是" if before != current else "否",
        }
    )

    return current, steps, cc_status


def is_meaningful_token(token: str) -> bool:
    """过滤空白与纯标点。"""
    token = token.strip()
    if not token:
        return False
    if re.fullmatch(r"[\W_]+", token, flags=re.UNICODE):
        return False
    return True


def segment_text(text: str, remove_stopwords: bool = False, min_len: int = 1) -> Dict[str, object]:
    """使用 jieba 进行基础分词，并附带过滤统计。"""
    try:
        raw_tokens = [token.strip() for token in jieba.cut(text, cut_all=False)]
    except Exception as exc:  # noqa: BLE001
        return {
            "raw_tokens": [],
            "tokens": [],
            "error": f"jieba 分词失败：{exc}",
            "stats": {"raw_count": 0, "filtered_count": 0, "removed_count": 0},
        }

    meaningful_tokens = [token for token in raw_tokens if is_meaningful_token(token)]
    filtered_tokens = []
    for token in meaningful_tokens:
        if remove_stopwords and token in STOPWORDS:
            continue
        if len(token) < min_len:
            continue
        filtered_tokens.append(token)

    return {
        "raw_tokens": meaningful_tokens,
        "tokens": filtered_tokens,
        "error": "",
        "stats": {
            "raw_count": len(meaningful_tokens),
            "filtered_count": len(filtered_tokens),
            "removed_count": len(meaningful_tokens) - len(filtered_tokens),
        },
    }


def get_word_freq(tokens: List[str], top_n: int = 5) -> Tuple[pd.DataFrame, Counter]:
    """统计词频并返回 Top N。"""
    counter = Counter(tokens)
    if not counter:
        return pd.DataFrame(columns=["词语", "频次"]), counter
    freq_df = pd.DataFrame(counter.most_common(top_n), columns=["词语", "频次"])
    return freq_df, counter


def pos_tag_text(text: str) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """使用 jieba.posseg 执行词性标注。"""
    records: List[Dict[str, str]] = []
    try:
        for item in pseg.cut(text):
            word = item.word.strip()
            if not is_meaningful_token(word):
                continue
            flag = item.flag
            records.append(
                {
                    "词语": word,
                    "词性标签": flag,
                    "词性中文说明": explain_pos(flag),
                }
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"词性标注失败：{exc}")
        return pd.DataFrame(columns=["词语", "词性标签", "词性中文说明"]), []

    return pd.DataFrame(records), records


@st.cache_resource(show_spinner=False)
def load_pkuseg_segmenter() -> Tuple[Optional[object], str]:
    """按需加载 pkuseg。"""
    try:
        import pkuseg  # type: ignore

        return pkuseg.pkuseg(), "pkuseg 已启用。"
    except Exception as exc:  # noqa: BLE001
        return None, f"pkuseg 不可用：{exc}"


@st.cache_resource(show_spinner=False)
def load_thulac_segmenter() -> Tuple[Optional[object], str]:
    """按需加载 thulac。"""
    try:
        import thulac  # type: ignore

        return thulac.thulac(seg_only=True), "thulac 已启用。"
    except Exception as exc:  # noqa: BLE001
        return None, f"thulac 不可用：{exc}"


def normalize_compare_tokens(tokens: List[str]) -> List[str]:
    """给算法对比模块统一清洗 token。"""
    return [token.strip() for token in tokens if is_meaningful_token(token)]


def build_tokenizer_result(
    name: str,
    tokens: Optional[List[str]] = None,
    available: bool = True,
    note: str = "",
) -> Dict[str, object]:
    """构造统一格式的算法结果。"""
    safe_tokens = normalize_compare_tokens(tokens or [])
    token_count = len(safe_tokens)
    unique_count = len(set(safe_tokens))
    avg_len = round(sum(len(token) for token in safe_tokens) / token_count, 2) if token_count else 0.0
    return {
        "算法名": name,
        "tokens": safe_tokens,
        "分词结果": " / ".join(safe_tokens),
        "词数": token_count,
        "不重复词数": unique_count,
        "平均词长": avg_len,
        "状态": "可用" if available else "不可用",
        "说明": note,
        "可用": available,
    }


def compare_tokenizers(text: str) -> List[Dict[str, object]]:
    """比较多种中文分词算法；可选库不可用时自动降级。"""
    results: List[Dict[str, object]] = []

    try:
        results.append(
            build_tokenizer_result(
                name="jieba 精确模式",
                tokens=list(jieba.cut(text, cut_all=False)),
                note="适合常规文本分析。",
            )
        )
    except Exception as exc:  # noqa: BLE001
        results.append(build_tokenizer_result("jieba 精确模式", available=False, note=f"运行失败：{exc}"))

    try:
        results.append(
            build_tokenizer_result(
                name="jieba 全模式",
                tokens=list(jieba.cut(text, cut_all=True)),
                note="尽可能找出所有可能的词。",
            )
        )
    except Exception as exc:  # noqa: BLE001
        results.append(build_tokenizer_result("jieba 全模式", available=False, note=f"运行失败：{exc}"))

    try:
        results.append(
            build_tokenizer_result(
                name="jieba 搜索引擎模式",
                tokens=list(jieba.cut_for_search(text)),
                note="切得更细，适合搜索召回。",
            )
        )
    except Exception as exc:  # noqa: BLE001
        results.append(build_tokenizer_result("jieba 搜索引擎模式", available=False, note=f"运行失败：{exc}"))

    pkuseg_segmenter, pkuseg_note = load_pkuseg_segmenter()
    if pkuseg_segmenter is not None:
        try:
            results.append(
                build_tokenizer_result(
                    name="pkuseg",
                    tokens=pkuseg_segmenter.cut(text),
                    note="北大分词工具，更适合观察与 jieba 的边界差异。",
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(build_tokenizer_result("pkuseg", available=False, note=f"运行失败：{exc}"))
    else:
        results.append(build_tokenizer_result("pkuseg", available=False, note=pkuseg_note))

    thulac_segmenter, thulac_note = load_thulac_segmenter()
    if thulac_segmenter is not None:
        try:
            raw_output = thulac_segmenter.cut(text, text=True)
            if isinstance(raw_output, str):
                tokens = raw_output.split()
            else:
                tokens = [item[0] if isinstance(item, (list, tuple)) else str(item) for item in raw_output]
            results.append(
                build_tokenizer_result(
                    name="thulac",
                    tokens=tokens,
                    note="清华分词工具，常用于教学与研究演示。",
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(build_tokenizer_result("thulac", available=False, note=f"运行失败：{exc}"))
    else:
        results.append(build_tokenizer_result("thulac", available=False, note=thulac_note))

    return results


def summarize_tokenizer_results(results: List[Dict[str, object]]) -> str:
    """根据各算法结果自动生成简短结论。"""
    available_results = [item for item in results if item["可用"]]
    unavailable_count = len([item for item in results if not item["可用"]])

    if not available_results:
        return "当前没有可用的分词算法，请先检查 jieba 或可选分词库安装情况。"

    richest = max(available_results, key=lambda item: item["词数"])
    leanest = min(available_results, key=lambda item: item["词数"])
    longest = max(available_results, key=lambda item: item["平均词长"])
    shortest = min(available_results, key=lambda item: item["平均词长"])
    segmentation_variants = {tuple(item["tokens"]) for item in available_results}

    conclusions = []
    if richest["算法名"] != leanest["算法名"]:
        conclusions.append(
            f"{richest['算法名']}切分最细，共得到{richest['词数']}个词；"
            f"{leanest['算法名']}更聚合，共得到{leanest['词数']}个词。"
        )
    if longest["算法名"] != shortest["算法名"]:
        conclusions.append(
            f"{longest['算法名']}的平均词长最高（{longest['平均词长']}），"
            f"{shortest['算法名']}的平均词长最低（{shortest['平均词长']}）。"
        )
    if len(segmentation_variants) > 1:
        conclusions.append("不同算法给出的切分边界存在差异，说明文本具有一定歧义性或领域依赖性。")
    else:
        conclusions.append("各算法输出基本一致，说明该文本的词边界相对清晰。")
    if unavailable_count:
        conclusions.append(f"当前有{unavailable_count}个可选算法未安装，系统已自动降级，不影响其余模块使用。")

    return " ".join(conclusions)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """导出 DataFrame 为 UTF-8 with BOM，便于中文表格下载。"""
    return df.to_csv(index=False).encode("utf-8-sig")


def render_algorithm_card(result: Dict[str, object]) -> None:
    """逐个展示算法输出。"""
    result_text = result["分词结果"] if result["分词结果"] else "当前无结果"
    st.markdown(
        f"""
        <div class="algo-result">
            <div class="algo-title">{html.escape(str(result["算法名"]))}</div>
            <div class="algo-meta">
                状态：{html.escape(str(result["状态"]))} ｜ 词数：{result["词数"]} ｜ 不重复词数：{result["不重复词数"]} ｜ 平均词长：{result["平均词长"]}
                <br>{html.escape(str(result["说明"]))}
            </div>
            <div class="text-block" style="min-height: 86px;">{html.escape(str(result_text))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """应用入口。"""
    inject_css()
    init_session_state()
    render_hero()

    input_placeholder = st.empty()

    case_col, desc_col = st.columns([2.2, 1])
    with case_col:
        selected_case = st.selectbox("预置案例库", list(EXAMPLE_CASES.keys()), key="selected_case")
    with desc_col:
        current_case = EXAMPLE_CASES[st.session_state["selected_case"]]
        render_soft_card("案例说明", html.escape(current_case["description"]))

    button_col1, button_col2, button_col3 = st.columns(3)
    with button_col1:
        use_example = st.button("使用示例文本", width="stretch")
    with button_col2:
        clear_text = st.button("清空", width="stretch")
    with button_col3:
        start_analysis = st.button("开始分析", type="primary", width="stretch")

    if use_example:
        st.session_state["input_text"] = EXAMPLE_CASES[selected_case]["text"]
        st.session_state["analysis_requested"] = False

    if clear_text:
        st.session_state["input_text"] = ""
        st.session_state["analysis_requested"] = False

    input_text = input_placeholder.text_area(
        "请输入待分析的中文文本",
        key="input_text",
        placeholder="可以直接输入文本，也可以从上方案例库载入示例内容。",
        height=200,
    )

    if start_analysis:
        if input_text.strip():
            st.session_state["analysis_requested"] = True
        else:
            st.session_state["analysis_requested"] = False
            st.warning("请输入文本或点击“使用示例文本”后再开始分析。")

    if not st.session_state["analysis_requested"]:
        render_soft_card(
            "开始使用",
            "上方输入区支持自由输入，也支持一键载入预置案例。点击“开始分析”后，将依次展示规范化、分词、词性标注与多算法对比结果。",
        )
        st.info("当前尚未开始分析。请输入文本或加载示例文本后点击“开始分析”。")
        return

    if not input_text.strip():
        st.info("输入内容为空，请重新输入文本。")
        return

    try:
        with st.spinner("正在进行文本规范化、词性标注与多算法对比..."):
            normalized_text, normalize_steps, opencc_status = normalize_text(input_text)
            pos_df, pos_records = pos_tag_text(normalized_text)
            tokenizer_results = compare_tokenizers(normalized_text)
            tokenizer_summary = summarize_tokenizer_results(tokenizer_results)
    except Exception as exc:  # noqa: BLE001
        st.error(f"分析过程发生异常：{exc}")
        return

    if not normalized_text.strip():
        st.warning("文本在规范化后变为空，请更换内容后重试。")
        return

    available_algorithms = [item for item in tokenizer_results if item["可用"]]
    render_metric_cards(
        [
            ("原始字符数", str(len(input_text)), "输入文本长度"),
            ("规范化后字符数", str(len(normalized_text)), "规范化结果长度"),
            ("词性标注数量", str(len(pos_records)), "有效词语数量"),
            ("可用算法数", str(len(available_algorithms)), "多分词算法对比参与数"),
        ]
    )

    tabs = st.tabs(["文本规范化", "中文分词", "词性标注", "多算法对比", "结果下载"])

    segmentation_result: Dict[str, object] = {"raw_tokens": [], "tokens": [], "stats": {}, "error": ""}
    freq_df = pd.DataFrame(columns=["词语", "频次"])

    with tabs[0]:
        render_section_heading(
            "NORMALIZATION",
            "文本规范化",
            "先把原始中文文本整理成更稳定的输入形式，便于后续分词与词性标注。",
        )
        norm_col1, norm_col2 = st.columns(2)
        with norm_col1:
            render_text_block("原始文本", input_text)
        with norm_col2:
            render_text_block("规范化结果", normalized_text)

        if "不可用" in opencc_status or "失败" in opencc_status:
            st.warning(opencc_status)
        else:
            st.success(opencc_status)

        st.markdown("#### 规范化步骤说明")
        render_step_list(normalize_steps)

    with tabs[1]:
        render_section_heading(
            "TOKENIZATION",
            "中文分词",
            "基于 jieba 进行基础分词，并结合停用词过滤、最短词长与词频统计观察结果变化。",
        )
        control_col1, control_col2 = st.columns([1, 1.3])
        with control_col1:
            st.checkbox("去停用词", key="remove_stopwords")
        with control_col2:
            st.slider("最短词长过滤", min_value=1, max_value=4, key="min_len")

        segmentation_result = segment_text(
            normalized_text,
            remove_stopwords=st.session_state["remove_stopwords"],
            min_len=st.session_state["min_len"],
        )
        freq_df, _ = get_word_freq(segmentation_result["tokens"], top_n=5)

        error_message = str(segmentation_result.get("error", ""))
        if error_message:
            st.error(error_message)
        else:
            stats = segmentation_result["stats"]
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            with stat_col1:
                st.metric("基础有效词数", stats["raw_count"])
            with stat_col2:
                st.metric("过滤后词数", stats["filtered_count"])
            with stat_col3:
                st.metric("被过滤词数", stats["removed_count"])

            tokens = segmentation_result["tokens"]
            if tokens:
                st.markdown("#### 分词结果（空格分隔）")
                st.code(" ".join(tokens))

                freq_left, freq_right = st.columns([1.1, 1])
                with freq_left:
                    st.markdown("#### 词频 Top 5")
                    st.dataframe(freq_df, width="stretch")
                with freq_right:
                    st.markdown("#### 词频柱状图")
                    chart_df = freq_df.set_index("词语")
                    st.bar_chart(chart_df["频次"], use_container_width=True)
            else:
                st.markdown(
                    '<div class="empty-state">当前过滤条件下没有剩余词语，请关闭停用词过滤或降低最短词长后重试。</div>',
                    unsafe_allow_html=True,
                )

    with tabs[2]:
        render_section_heading(
            "POS TAGGING",
            "词性标注",
            "将词语映射为名词、动词、形容词等词性类别，帮助理解文本的语法结构。",
        )
        render_pos_tokens(pos_records)
        st.markdown("#### 词性标注表")
        st.dataframe(pos_df, width="stretch")
        st.caption(
            "常见词性说明：n=名词，v=动词，a=形容词，d=副词，m=数词，q=量词，"
            "r=代词，p=介词，c=连词，u=助词。"
        )

    with tabs[3]:
        render_section_heading(
            "ALGORITHM BATTLE",
            "多分词算法对比",
            "比较精确模式、全模式、搜索模式及可选工具的切分边界，直观看到中文歧义对结果的影响。",
        )
        st.markdown("#### 歧义测试推荐句")
        st.caption("点击下方句子可一键填充到顶部输入框，并立即重新分析。")
        amb_col1, amb_col2, amb_col3 = st.columns(3)
        recommended_sentences = ["南京市长江大桥", "研究生命起源", "乒乓球拍卖完了"]

        if amb_col1.button(recommended_sentences[0], width="stretch"):
            st.session_state["pending_input_text"] = recommended_sentences[0]
            st.session_state["analysis_requested"] = True
            rerun_app()
        if amb_col2.button(recommended_sentences[1], width="stretch"):
            st.session_state["pending_input_text"] = recommended_sentences[1]
            st.session_state["analysis_requested"] = True
            rerun_app()
        if amb_col3.button(recommended_sentences[2], width="stretch"):
            st.session_state["pending_input_text"] = recommended_sentences[2]
            st.session_state["analysis_requested"] = True
            rerun_app()

        compare_df = pd.DataFrame(
            [
                {
                    "算法名": item["算法名"],
                    "状态": item["状态"],
                    "词数": item["词数"],
                    "不重复词数": item["不重复词数"],
                    "平均词长": item["平均词长"],
                    "说明": item["说明"],
                }
                for item in tokenizer_results
            ]
        )
        st.markdown("#### 对比表格")
        st.dataframe(compare_df, width="stretch")

        available_df = compare_df[compare_df["状态"] == "可用"].copy()
        if not available_df.empty:
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.markdown("#### 各算法词数比较")
                st.bar_chart(available_df.set_index("算法名")["词数"], use_container_width=True)
            with chart_col2:
                st.markdown("#### 各算法平均词长比较")
                st.bar_chart(available_df.set_index("算法名")["平均词长"], use_container_width=True)
        else:
            st.markdown(
                '<div class="empty-state">当前没有可用于绘图的算法结果。</div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### 自动对比分析")
        render_soft_card("分析结论", html.escape(tokenizer_summary))

        st.markdown("#### 各算法详细结果")
        for tokenizer_result in tokenizer_results:
            render_algorithm_card(tokenizer_result)

    with tabs[4]:
        render_section_heading(
            "EXPORT",
            "结果下载",
            "将分词结果、词频统计和词性标注表导出，便于截图、写实验报告或课堂提交。",
        )
        tokens = segmentation_result.get("tokens", [])
        segment_export_text = (
            "原始文本：\n"
            f"{input_text}\n\n"
            "规范化结果：\n"
            f"{normalized_text}\n\n"
            "分词结果：\n"
            f"{' '.join(tokens) if tokens else '当前无分词结果'}\n"
        )
        download_col1, download_col2, download_col3 = st.columns(3)
        with download_col1:
            st.download_button(
                label="下载分词结果",
                data=segment_export_text.encode("utf-8-sig"),
                file_name="segment_result.txt",
                mime="text/plain",
                width="stretch",
            )
        with download_col2:
            st.download_button(
                label="下载词频统计",
                data=df_to_csv_bytes(freq_df),
                file_name="word_frequency.csv",
                mime="text/csv",
                width="stretch",
            )
        with download_col3:
            st.download_button(
                label="下载词性标注表",
                data=df_to_csv_bytes(pos_df),
                file_name="pos_tags.csv",
                mime="text/csv",
                width="stretch",
            )

        render_soft_card(
            "导出说明",
            "下载内容已按课堂展示场景整理为 UTF-8 编码，便于直接打开、截图或附在实验报告中。",
        )


if __name__ == "__main__":
    main()
