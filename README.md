# 多面手中文词法分析 Web 应用

一个面向课程作业与课堂展示场景的中文词法分析项目。应用将文本规范化、中文分词、词性标注、多算法对比和结果导出整合进同一个 Streamlit 页面里，适合用来演示“计算机如何处理中文文本”。

## 页面预览

![项目首页预览](docs/home.png)

## 项目亮点

- 文本规范化：自动完成多余空白清理、特殊符号清理、全角转半角、标点统一，以及基于 OpenCC 的繁体转简体。
- 中文分词：基于 `jieba` 进行分词，并支持停用词过滤、最短词长控制、词频 Top 5 和柱状图展示。
- 词性标注：使用 `jieba.posseg` 输出词性标签，并提供中文释义表格与彩色词性标签展示。
- 多算法对比：同屏比较 `jieba` 精确模式、全模式、搜索引擎模式，以及可选的 `pkuseg`、`thulac`。
- 自动分析总结：根据不同算法的词数、平均词长和切分边界差异自动生成简短结论。
- 结果导出：支持下载分词结果、词频统计和词性标注表，便于截图、写实验报告或课堂提交。
- 展示友好：内置新闻文本、日常叙述、书面说明、歧义句、繁体/全角/特殊符号文本等示例案例。

## 技术栈

- Python 3.9+
- Streamlit
- jieba
- pandas
- opencc-python-reimplemented
- pkuseg
- thulac

## 适用场景

- 自然语言处理课程作业展示
- 中文分词与词性标注实验演示
- 不同中文分词算法的课堂对比讲解
- 中文文本预处理流程的可视化展示

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/Sunny-XiaBug/chinese-lexical-analyzer.git
cd chinese-lexical-analyzer
```

### 2. 安装依赖

```bash
python3 -m pip install -r requirements.txt
```

### 3. 启动应用

```bash
streamlit run app.py
```

启动后在浏览器访问：

```text
http://localhost:8501
```

## 使用说明

1. 在顶部输入区粘贴待分析的中文文本，或从预置案例库中一键载入示例文本。
2. 点击“开始分析”，系统会自动执行规范化、分词、词性标注和多算法对比。
3. 在页面标签页中依次查看“文本规范化”“中文分词”“词性标注”“多算法对比”“结果下载”。
4. 如需写实验报告，可直接下载 TXT / CSV 结果文件。

## 功能模块说明

### 文本规范化

- 去除多余空白与空行
- 清理常见装饰性符号和噪声字符
- 全角字符转半角
- 中英文标点统一
- OpenCC 简繁转换

### 中文分词

- 基础分词结果展示
- 去停用词选项
- 最短词长过滤
- 词频统计表
- 词频柱状图

### 词性标注

- 词语级词性标签输出
- 常见词性中文解释
- 彩色标签可视化展示

### 多算法对比

- `jieba` 精确模式
- `jieba` 全模式
- `jieba` 搜索引擎模式
- `pkuseg`
- `thulac`

项目对可选依赖做了优雅降级处理：如果 `OpenCC`、`pkuseg` 或 `thulac` 在当前环境中不可用，应用仍可正常运行其余功能。

## 项目结构

```text
.
├── app.py
├── requirements.txt
├── README.md
└── docs/
    └── home.png
```

## 课程展示建议

- 先用“新闻文本”展示标准文本处理流程
- 再切换到“歧义句”观察不同算法的切分差异
- 最后导出结果，用于实验报告或课堂答辩材料

## 仓库地址

[Sunny-XiaBug/chinese-lexical-analyzer](https://github.com/Sunny-XiaBug/chinese-lexical-analyzer)
