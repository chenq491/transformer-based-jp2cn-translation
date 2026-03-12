# 基于Transformer的中日文本机器翻译

## 项目介绍

本项目是基于 Transformer 的中日文本翻译

## 环境依赖

1. `pytorch`
2. `sentencepiece`
3. `sklearn`
4. `sacrebleu`
5. `matplotlib`
6. `pandas`

## 目录结构描述

```
filetree 
├── /data/
│  ├── data.xlsx 	 // 原始数据集
│  ├── spm.en.nopretok.model	 // 英文分词器
│  ├── spm.zh.nopretok.model	 // 中文分词器
|  ├── spm.ja.nopretok.model	 // 日文分词器
|  ├── train.txt	 // 训练集
|  ├── val.txt	     // 验证集
|  ├── vocab_cn.pkl	 // 中文词汇表
|  └── vocab_jp.pkl  // 日文词汇表
├── /result/		// 模型训练结果
│  ├── /checkpoints/ // 训练好的模型
│  ├── /loss/        // 训练过程的损失信息
|  └── /predict/     // 预测结果
├── README.md   	 // 帮助文档
├── train.py	     // 包含训练、测试、评估功能函数
├── data_load.py	 // 包含数据集预处理、加载功能函数
├── predict.py	     // 使用模型进行翻译并计算指标
├── config.py	     // 模型配置文件
├── Transformer.py	 // 模型架构文件
└── utils		     // 一些工具函数文件
```

## 数据集

集智数据集经典小说中日文句子翻译对齐数据集[[link]](https://www.jizhi-dataset.top/index.php/index/category/detail/15)

下载后放入`data`文件夹中，重命名为`data.xlsx`

## 分词器

中文分词器来源于 Sentencepiece-chinese-bbpe[[link]](https://github.com/DezhiKong00/Sentencepiece-chinese-bbpe)

日文和英文分词器来源于 JParaCrawl 语料库[[link]](https://www.kecl.ntt.co.jp/icl/lirg/jparacrawl/)

可以使用英文分词器对中文进行分词，效果较差

分词器放入`data`文件夹中

## 训练好模型下载地址

base模型和small模型[[link]](https://pan.baidu.com/s/1NjC3ooz-WPg5msFGWRQx6g?pwd=tkxj)

## 使用教程

运行 `data_load.py` 文件可以根据数据集 `data.xlsx` 生成训练集、验证集和中文、日文词汇表

运行 `train.py` 文件可以训练模型，模型配置来自 `config.py` 文件，训练时生成`out.log`文件记录日志，同时保存损失到 `loss.json`文件中，每一轮根据验证损失保存模型为`best_model_ckpt.pth`

运行 `predict.py` 文件可以使用指定模型进行翻译，并计算BLEU、翻译每句耗时、模型参数量等指标，结果保存到`result.json`文件，文件中有 `original`（原句）、`reference`（参考译文）、`predict`（翻译结果）、`bleu`、`cost_time`（每句耗时）字段

## 结果

训练损失图（base模型）

![训练损失图](./result/loss/base.png)

训练损失图（small模型）

![训练损失图](./result/loss/small.png)