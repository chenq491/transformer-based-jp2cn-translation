import torch.nn as nn
from Transformer import Seq2SeqTransformer
from tqdm import tqdm
import time
from utils import *
from data_load import *
from torch.utils.data import DataLoader
import sys
import json

config = Config()


def train_epoch(model, train_iter, optimizer, loss_fn):
    model.train()
    losses = 0
    for idx, (src, tgt) in tqdm(enumerate(train_iter), total=len(train_iter)):
        # 将数据放入相应设备
        src, tgt = src.to(config.device), tgt.to(config.device)
        # 与实际应用场景对齐，实际预测中是不知道序列终点位置的，去除结束字符来模拟这种过程
        # 也确保了输入与输出对齐且相差一个位置，输出的结果是从第一个字符开始而非开始字符，因此计算损失时用tgt[1:,:]来计算
        tgt_input = tgt[:-1, :]

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input)  # 生成掩码矩阵

        logits = model(src, tgt_input, src_mask, tgt_mask, src_padding_mask,
                       tgt_padding_mask, src_padding_mask)

        optimizer.zero_grad()  # 参数梯度归零

        tgt_out = tgt[1:, :]
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]),
                       tgt_out.reshape(-1).long())

        # 将两个二维张量reshape为一维张量进行loss计算
        loss.backward()  # 反向传播

        optimizer.step()  # 根据累计梯度更新参数
        losses += loss.item()
    return losses / len(train_iter)


def evaluate(model, val_iter, loss_fn):
    model.eval()  # 模型切换到评估模式
    losses = 0  # 过程与训练相似，去除了更新参数的部分
    for idx, (src, tgt) in enumerate(val_iter):
        src = src.to(config.device)
        tgt = tgt.to(config.device)

        tgt_input = tgt[:-1, :]

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input)

        logits = model(src, tgt_input, src_mask, tgt_mask, src_padding_mask,
                       tgt_padding_mask, src_padding_mask)
        tgt_out = tgt[1:, :]
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]),
                       tgt_out.reshape(-1))
        losses += loss.item()

    return losses / len(val_iter)


def train_fn(train_iter, val_iter):
    transformer = Seq2SeqTransformer(config.NUM_ENCODER_LAYERS,
                                     config.NUM_DECODER_LAYERS, config.EMB_SIZE,
                                     config.SRC_VOCAB_SIZE, config.TGT_VOCAB_SIZE,
                                     config.FFN_HID_DIM, config.NHEAD)

    for p in transformer.parameters():  # 获取模型的所有可学习参数
        if p.dim() > 1:  # 一般权重矩阵是多维的，偏置项是一维的
            nn.init.xavier_uniform_(p)  # Xavier初始化，加速训练

    transform = transformer.to(config.device)  # 将模型移动到GPU上

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=config.PAD_IDX)  # 采用交叉熵损失并忽略填充位置的损失

    # 采用paper中所用的optimizer的参数，学习率没有按照paper中的方法计算
    optimizer = torch.optim.Adam(transform.parameters(),
                                 lr=0.00001,
                                 betas=(0.9, 0.98),
                                 eps=1e-9)

    train_losses = []
    val_losses = []

    best_val_loss = float('inf')
    for epoch in range(1, config.NUM_EPOCHS + 1):
        start_time = time.time()
        train_loss = train_epoch(transformer, train_iter, optimizer, loss_fn)
        val_loss = evaluate(transformer, val_iter, loss_fn)
        end_time = time.time()
        print(
            f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}, "
            f"Epoch time = {(end_time - start_time):.3f}s")
        # 记录loss
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        loss_data = {"train_loss": train_losses, "val_loss": val_losses}
        with open('loss.json', 'w') as file:
            json.dump(loss_data, file)

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(transformer.state_dict(), f'best_model_ckpt.pth')
            print(f"模型已更新并保存为'best_model_ckpt.pth'")

    plot_losses(train_losses, val_losses)


if __name__ == "__main__":
    log_file = open('out.log', 'a', buffering=1)
    sys.stdout = log_file
    print("---------LOG at {}---------".format(time.strftime('%Y-%m-%d %H:%M:%S')))

    # datacn, datajp = load_data('data/data.xlsx')
    # train_cn, val_cn, train_jp, val_jp = data_split(datacn, datajp, test_size=0.25)

    train_cn, train_jp = load_data_txt('data/train.txt')
    val_cn, val_jp = load_data_txt('data/val.txt')
    print(f"train:{len(train_cn)}  val:{len(val_cn)}")

    vocab_cn = pkl.load(open('data/vocab_cn.pkl', 'rb'))
    vocab_jp = pkl.load(open('data/vocab_jp.pkl', 'rb'))
    print(f"vocabcn:{len(vocab_cn)}  vocabjp:{len(vocab_jp)}")

    train = word2Id(train_cn, train_jp, vocab_cn, vocab_jp)
    val = word2Id(val_cn, val_jp, vocab_cn, vocab_jp)

    train_iter = DataLoader(train, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=generate_batch)
    val_iter = DataLoader(val, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=generate_batch)

    train_fn(train_iter, val_iter)
