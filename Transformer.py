import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import (TransformerEncoder, TransformerDecoder,
                      TransformerEncoderLayer, TransformerDecoderLayer)
import math


class Seq2SeqTransformer(nn.Module):

    def __init__(self,
                 num_encoder_layers: int,
                 num_decoder_layers: int,
                 emb_size: int,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 dim_feedforward: int = 512,
                 nhead: int = 8,
                 dropout: float = 0.1):
        """
        num_encoder_layers: 编码器层数
        num_decoder_layers:解码器层数
        emb_size:嵌入向量维度
        src_vocab_size:源语言词汇表大小
        tgt_vocab_size:目标语言词汇表大小
        dim_feedforward:前馈神经网络的隐藏层维度
        dropout:dropout概率
        """
        super(Seq2SeqTransformer, self).__init__()
        # 编码层
        encoder_layer = TransformerEncoderLayer(
            d_model=emb_size, nhead=nhead, dim_feedforward=dim_feedforward)
        # 编码器部分
        self.transformer_encoder = TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers)
        # 解码层
        decoder_layer = TransformerDecoderLayer(
            d_model=emb_size, nhead=nhead, dim_feedforward=dim_feedforward)
        # 解码器部分
        self.transformer_decoder = TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers)

        self.generator = nn.Linear(emb_size, tgt_vocab_size)  # 为什么没加softmax？
        # 创建词嵌入层
        self.src_tok_emb = TokenEmbedding(src_vocab_size, emb_size)
        self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, emb_size)
        # 创建位置编码层
        self.positional_encoding = PositionalEncoding(emb_size,
                                                      dropout=dropout)

    def forward(self, src: Tensor, trg: Tensor, src_mask: Tensor,
                tgt_mask: Tensor, src_padding_mask: Tensor,
                tgt_padding_mask: Tensor, memory_key_padding_mask: Tensor):
        # padding_mask用于处理padding的相关信息，mask用于防止看到未来信息，确保每个位置只能看到过去信息
        src_emb = self.positional_encoding(self.src_tok_emb(src))
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(trg))
        memory = self.transformer_encoder(
            src_emb, src_mask, src_padding_mask)  # memory就是编码器输出的键和值（K,V）
        outs = self.transformer_decoder(tgt_emb, memory, tgt_mask, None,
                                        tgt_padding_mask,
                                        memory_key_padding_mask)
        return self.generator(outs)  # 对编码器输出结果进行映射，如果加上softmax就是将其映射为预测词的概率分布

    def encode(self, src: Tensor, src_mask: Tensor):
        return self.transformer_encoder(
            self.positional_encoding(self.src_tok_emb(src)), src_mask)

    def decode(self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor):
        return self.transformer_decoder(
            self.positional_encoding(self.tgt_tok_emb(tgt)), memory, tgt_mask)


class PositionalEncoding(nn.Module):

    def __init__(self, emb_size: int, dropout, maxlen: int = 5000):
        super(PositionalEncoding, self).__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) /
                        emb_size)
        # 生成一个只有emb_size一半长度的张量作为缩减因子，不包含emb_size这个位，以避免长度超过
        # emb_size就是paper中的d_model
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        # 共有maxlen个位置，每个位置由emb_size长度向量进行编码，也就是一个词对应的嵌入向量
        pos_embedding[:, 0::2] = torch.sin(pos * den)  # 偶数维度上进行正弦计算
        pos_embedding[:, 1::2] = torch.cos(pos * den)  # 奇数维度上进行余弦计算
        pos_embedding = pos_embedding.unsqueeze(-2)  # 加入批次维度，允许位置编码在批次维度上进行广播

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding',
                             pos_embedding)  # 持久化张量，在模型训练和推理过程中保持不变

    def forward(self, token_embedding: Tensor):
        return self.dropout(
            token_embedding +
            self.pos_embedding[:token_embedding.size(0), :])  # 位置向量+嵌入向量


class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size: int, emb_size):
        super(TokenEmbedding, self).__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, tokens: Tensor):
        return self.embedding(tokens.long()) * math.sqrt(
            self.emb_size)  # 嵌入向量乘以缩放因子
