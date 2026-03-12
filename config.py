import pickle as pkl
import torch


class Config:

    def __init__(self):
        self.EMB_SIZE = 512  # 词向量维度
        self.NHEAD = 8  # 多头注意力的头数
        self.FFN_HID_DIM = 2048  # feedforward网络隐藏层维度
        self.BATCH_SIZE = 16  # 批量大小
        self.NUM_ENCODER_LAYERS = 6  # 编码器层数
        self.NUM_DECODER_LAYERS = 6  # 解码器层数
        self.NUM_EPOCHS = 50  # 训练轮数

        self.vocab_cn = pkl.load(open('data/vocab_cn.pkl', 'rb'))
        self.vocab_jp = pkl.load(open('data/vocab_jp.pkl', 'rb'))

        self.PAD_IDX = self.vocab_jp['<PAD>']
        self.BOS_IDX = self.vocab_jp['<BOS>']
        self.EOS_IDX = self.vocab_jp['<EOS>']
        self.SRC_VOCAB_SIZE = len(self.vocab_jp)
        self.TGT_VOCAB_SIZE = len(self.vocab_cn)

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
