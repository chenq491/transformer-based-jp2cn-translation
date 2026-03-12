import matplotlib.pyplot as plt
import torch
from config import Config

config = Config()


def plot_losses(train_losses, val_losses):
    """画出并保存训练和验证损失图"""
    plt.figure(figsize=(10, 5))

    # 画训练损失
    plt.plot(train_losses, label='Training Loss', color='blue')

    # 画验证损失
    plt.plot(val_losses, label='Validation Loss', color='green')

    plt.title('Training and Validation Loss vs. Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 保存图片
    plt.savefig('training_and_validation_loss.png')
    plt.show()


def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones(
        (sz, sz), device=config.device)) == 1).transpose(0,
                                                         1)  # 创建一个下三角矩阵，作为mask
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(
        mask == 1, float(0.0))
    # 对mask进行填充，-inf在softmax操作中代表了0，即该位置权重为0，达到屏蔽未来信息的目的
    # 0 在 softmax中表示对当前位置权重不造成影响
    return mask


def create_mask(src, tgt):
    src_seq_len = src.shape[0]
    tgt_seq_len = tgt.shape[0]

    tgt_mask = generate_square_subsequent_mask(tgt_seq_len)  # 生成解码器的掩码矩阵
    src_mask = torch.zeros(
        (src_seq_len, src_seq_len),
        device=config.device).type(torch.bool)  # 生成编码器的全零布尔型掩码矩阵

    src_padding_mask = (src == config.PAD_IDX).transpose(
        0, 1)  # 找到填充的位置，从而生成填充的掩码矩阵
    tgt_padding_mask = (tgt == config.PAD_IDX).transpose(0, 1)
    return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask