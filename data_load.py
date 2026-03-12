import pandas as pd
import sentencepiece as spm
from collections import Counter
import pickle as pkl
from sklearn.model_selection import train_test_split
import torch
from config import Config
from torch.nn.utils.rnn import pad_sequence

config = Config()


def build_vocab(data, filename, min_freq=2):
    """
    根据训练集构建词汇表，存储
    :param data: 训练集，分好词后
    :param filename: 存储路径
    :param min_freq: 最低词频
    """
    counter = Counter()
    for sentence in data:
        counter.update(sentence)

    print(len(counter))
    filtered_sorted = sorted(
        [(word, freq) for word, freq in counter.items() if freq >= min_freq],
        key=lambda x: (-x[1], x[0]))
    vocab_list = ['<UNK>', '<PAD>', '<BOS>', '<EOS>'
                  ] + [word for word, freq in filtered_sorted]

    vocab = {}
    for idx, word in enumerate(vocab_list):
        vocab[word] = idx
    pkl.dump(vocab, open(filename, 'wb'))


def word2Id(data_cn, data_jp, vocab_cn, vocab_jp):
    """
    输入:句子列表，句子为分好后的单词列表
    将文本转为词汇表中的id表示
    """
    content = []
    for (sentence_cn, sentence_jp) in zip(data_cn, data_jp):
        word_id_cn = torch.tensor([
            vocab_cn.get(word_cn, vocab_cn['<UNK>']) for word_cn in sentence_cn
        ])
        word_id_jp = torch.tensor([
            vocab_jp.get(word_jp, vocab_jp['<UNK>']) for word_jp in sentence_jp
        ])

        content.append((word_id_jp, word_id_cn))
    return content


def load_data(path):
    """加载数据集并进行分词"""
    data = pd.read_excel(path, sheet_name='Sheet1')
    datajp = data['日文翻译'].tolist()
    datacn = data['中文原句'].tolist()
    ja_tokenizer = spm.SentencePieceProcessor()
    ja_tokenizer.load('data/spm.ja.nopretok.model')
    zh_tokenizer = spm.SentencePieceProcessor()
    zh_tokenizer.load("data/spm.zh.nopretok.model")

    for i in range(len(datajp)):
        datajp[i] = ja_tokenizer.EncodeAsPieces(datajp[i])
        datajp[i] = [token.lstrip("▁") for token in datajp[i] if token != "▁"]
    for i in range(len(datacn)):
        datacn[i] = zh_tokenizer.EncodeAsPieces(datacn[i])
        datacn[i] = [token.lstrip("▁") for token in datacn[i] if token != "▁"]
    return datacn, datajp


def data_split(datacn, datajp, test_size=0.25):
    """划分训练集和验证集"""
    train_cn, val_cn, train_jp, val_jp = train_test_split(datacn,
                                                          datajp,
                                                          test_size=test_size,
                                                          random_state=42,
                                                          shuffle=True,
                                                          stratify=None)
    print('train_cn:', len(train_cn), 'val_cn:', len(val_cn))
    return train_cn, val_cn, train_jp, val_jp


def generate_batch(data_batch):
    """生成批量数据时添加首尾词元并填充句子"""
    ja_batch, en_batch = [], []
    for (ja_item, en_item) in data_batch:
        ja_batch.append(
            torch.cat([
                torch.tensor([config.BOS_IDX]), ja_item,
                torch.tensor([config.EOS_IDX])
            ],
                dim=0))
        en_batch.append(
            torch.cat([
                torch.tensor([config.BOS_IDX]), en_item,
                torch.tensor([config.EOS_IDX])
            ],
                dim=0))
    ja_batch = pad_sequence(ja_batch, padding_value=config.PAD_IDX)
    en_batch = pad_sequence(en_batch, padding_value=config.PAD_IDX)
    return ja_batch, en_batch


def load_data_txt(path):
    """读取txt文件的数据"""
    with open(path, "r", encoding="utf-8") as f:
        data = f.readlines()
    datacn = []
    datajp = []
    for line in data:
        line = line.split("\t")
        datacn.append(line[-2].strip("\n").strip(" "))
        datajp.append(line[-1].strip("\n").strip(" "))
    ja_tokenizer = spm.SentencePieceProcessor()
    ja_tokenizer.load('data/spm.ja.nopretok.model')
    zh_tokenizer = spm.SentencePieceProcessor()
    zh_tokenizer.load("data/spm.zh.nopretok.model")

    for i in range(len(datajp)):
        datajp[i] = ja_tokenizer.EncodeAsPieces(datajp[i])
        datajp[i] = [token.lstrip("▁") for token in datajp[i] if token != "▁"]
    for i in range(len(datacn)):
        datacn[i] = zh_tokenizer.EncodeAsPieces(datacn[i])
        datacn[i] = [token.lstrip("▁") for token in datacn[i] if token != "▁"]
    return datacn, datajp


def write_data(datapath, datacn, datajp):
    """写入txt文件"""
    with open(datapath, 'w', encoding='utf-8') as o:
        for i in range(len(datacn)):
            o.write(''.join(datacn[i]) + "\t" + ''.join(datajp[i]) + "\n")


if __name__ == "__main__":
    # 数据集预处理
    datacn, datajp = load_data("data/data.xlsx")
    train_cn, val_cn, train_jp, val_jp = data_split(datacn, datajp, test_size=0.25)

    build_vocab(train_cn, 'data/vocab_cn.pkl')
    build_vocab(train_jp, 'data/vocab_jp.pkl')
    vocab_cn = pkl.load(open('data/vocab_cn.pkl', 'rb'))
    vocab_jp = pkl.load(open('data/vocab_jp.pkl', 'rb'))
    print(len(vocab_cn), len(vocab_jp))

    write_data("data/train.txt", train_cn, train_jp)
    write_data("data/val.txt", val_cn, val_jp)
