import torch
from train import generate_square_subsequent_mask
from config import Config
from Transformer import Seq2SeqTransformer
import sentencepiece as spm
import sacrebleu
from data_load import load_data_txt
import time
import json
from tqdm import tqdm
import random

random.seed(0)
config = Config()


def greedy_decode(model, src, src_mask, max_len, start_symbol):
    # 用训练好的模型进行贪婪解码
    src = src.to(config.device)
    src_mask = src_mask.to(config.device)
    memory = model.encode(src, src_mask)  # 编码得到输出
    ys = torch.ones(1, 1).fill_(start_symbol).type(torch.long).to(
        config.device)  # 初始化预测输出序列，第一个为开始字符
    for i in range(max_len - 1):
        memory = memory.to(config.device)
        # 创建全False掩码，此时不需要对记忆进行遮挡
        memory_mask = torch.zeros(ys.shape[0], memory.shape[0]).to(
            config.device).type(torch.bool)
        # 根据逐渐生成的预测输出来生成相应掩码矩阵，保证解码过程中不会泄露未来信息
        tgt_mask = (generate_square_subsequent_mask(ys.size(0)).type(
            torch.bool)).to(config.device)
        out = model.decode(ys, memory, tgt_mask)
        out = out.transpose(0, 1)  # 输出格变为（vocab_size,ys_seq_len）
        prob = model.generator(out[:, -1])  # 选取最后一个维度输出向量，也就是当前时间步预测的词向量进行映射
        _, next_word = torch.max(prob, dim=1)  # 选取概率最大的一个词
        next_word = next_word.item()  # 取出标量值
        ys = torch.cat(
            [ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)],
            dim=0)  # 将预测词与先前预测的词序列拼接
        if next_word == config.EOS_IDX:  # 如果预测到结束则终止预测
            break
    return ys


def translate(model, src, src_vocab, tgt_vocab, src_tokenizer):
    model.eval()  # 开启model评估模式
    model.to(config.device)

    tokens_str = src_tokenizer.EncodeAsPieces(src)
    tokens_str = [token.lstrip("▁") for token in tokens_str if token != "▁"]

    # 对src进行映射并加上开始和结束符号，得到索引表示
    tokens = [config.BOS_IDX] + [
        src_vocab.get(tok, 0) for tok in tokens_str
    ] + [config.EOS_IDX]
    num_tokens = len(tokens)
    # 将其转换为长整型并reshape为一个维度一个词向量形式
    src = (torch.LongTensor(tokens).reshape(num_tokens, 1))
    src_mask = (torch.zeros(num_tokens,
                            num_tokens)).type(torch.bool)  # 全False掩码
    # 进行贪婪解码，max_len中的+5是为了预防模型预测出比输入长太多的序列
    tgt_tokens = greedy_decode(model,
                               src,
                               src_mask,
                               max_len=num_tokens + 5,
                               start_symbol=config.BOS_IDX).flatten()

    # 将输出的索引映射为字符并且替换开始和结束符号为空
    return "".join([next((k for k, v in tgt_vocab.items() if v == tok), None)
                    for tok in tgt_tokens]).replace("<BOS>",
                                                    "").replace("<EOS>", "")


def computeBLEU(src_val, src_tokenizer, tgt_val, model, count=1000):
    """计算bleu指标"""
    start_time = time.time()
    src, tgt, pre = [], [], []
    # 随机抽取样本
    indexs = [random.randint(0, len(src_val) - 1) for _ in range(count)]
    # 所有样本的bleu总和
    total_bleu = 0.0
    for i in tqdm(indexs):
        predict = translate(model, src_val[i], config.vocab_jp, config.vocab_cn, src_tokenizer)
        bleu = sacrebleu.corpus_bleu([predict], [[tgt_val[i]]], tokenize='zh')
        total_bleu += bleu.score

        src.append(src_val[i])
        tgt.append(tgt_val[i])
        pre.append(predict)
    end_time = time.time()
    cost_time = ((end_time - start_time) * 1000) / count
    result = {"original": src, "reference": tgt, "predict": pre, "bleu": total_bleu / count, "cost_time": cost_time}
    return result


if __name__ == "__main__":
    transformer = Seq2SeqTransformer(config.NUM_ENCODER_LAYERS,
                                     config.NUM_DECODER_LAYERS,
                                     config.EMB_SIZE, config.SRC_VOCAB_SIZE,
                                     config.TGT_VOCAB_SIZE, config.FFN_HID_DIM,
                                     config.NHEAD)
    transformer.load_state_dict(torch.load("result/checkpoints/base.pth"))

    # 计算模型参数量
    total = sum([param.nelement() for param in transformer.parameters()])
    print('Number of parameter: % .4fM' % (total / 1e6))

    # 计算bleu指标
    ja_tokenizer = spm.SentencePieceProcessor()
    ja_tokenizer.load("data/spm.ja.nopretok.model")
    val_cn, val_jp = load_data_txt('data/val.txt')
    for i in range(len(val_jp)):
        val_cn[i] = ''.join(val_cn[i])
        val_jp[i] = ''.join(val_jp[i])
    result = computeBLEU(val_jp, ja_tokenizer, val_cn, transformer)
    print(result["bleu"], result["cost_time"])
    with open('result.json', 'w') as file:
        json.dump(result, file)
