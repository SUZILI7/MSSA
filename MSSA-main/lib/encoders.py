import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, SwinModel, ViTModel
import logging
from torch.nn import functional as F
from transformers.models.cvt.convert_cvt_original_pytorch_checkpoint_to_pytorch import attention

import numpy as np  # 添加这行
import math  # 添加这行

logger = logging.getLogger(__name__)


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.)


def get_text_encoder(opt):
    txt_enc = EncoderText_BERT(opt)   
    return txt_enc


def get_image_encoder(opt):
    img_enc = VisionTransEncoder(opt)
    return img_enc


class AttentionFusion(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionFusion, self).__init__()
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, features_list):
        attention_scores = []
        for features in features_list:
            score = self.fc(features.mean(dim=1))
            attention_scores.append(score)
        attention_scores = torch.cat(attention_scores, dim=1)
        attention_weights = F.softmax(attention_scores, dim=1)

        fused_features = 0
        for i, features in enumerate(features_list):
            fused_features += attention_weights[:, i].unsqueeze(1).unsqueeze(2) * features

        return fused_features

class VisionTransEncoder(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt

        # Swin model
        if 'swin' in opt.vit_type:
            self.visual_encoder = SwinModel.from_pretrained("microsoft/swin-base-patch4-window7-224")
            opt.num_patches = 49
            print('swin model')
        else:
            self.visual_encoder = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
            opt.num_patches = 384
            print('vit model')

        # dimension transform
        if opt.embed_size == self.visual_encoder.config.hidden_size:
            self.vision_proj = nn.Identity()
        else:
            self.vision_proj = nn.Linear(self.visual_encoder.config.hidden_size, opt.embed_size)

        # 全连接层
        self.fc_local = nn.Linear(opt.embed_size, opt.embed_size)
        self.fc_global = nn.Linear(opt.embed_size, opt.embed_size)
        self.fc_weight = nn.Linear(opt.embed_size, 1)
        self.vision_fc = nn.Linear(1536, 512)

        # 添加多尺度特征保存
        self.multiscale_attention_maps = []

    def forward(self, images):
        # 提取多层局部特征和全局特征
        outputs = self.visual_encoder(images, output_hidden_states=True)

        img_feats = outputs.last_hidden_state
        img_feats = self.vision_proj(img_feats)

        # 提取多层的局部特征
        local_features_1 = outputs.hidden_states[1]
        local_features_3 = outputs.hidden_states[3]
        local_features_5 = outputs.hidden_states[5]

        # 投影到相同的特征空间
        local_features_1 = self.vision_proj(local_features_1)
        local_features_3 = self.vision_proj(local_features_3)
        local_features_5 = self.vision_proj(local_features_5)

        # 全局特征
        global_features = outputs.last_hidden_state[:, 0, :]
        global_features = self.vision_proj(global_features)

        # 将全局特征扩展为与局部特征相同的形状
        global_features_expanded = global_features.unsqueeze(1).expand(-1, local_features_1.size(1), -1)

        # 1. 将全局特征和多层局部特征分别经过全连接层得到嵌入向量
        local_embed_1 = self.fc_local(local_features_1)
        local_embed_3 = self.fc_local(local_features_3)
        local_embed_5 = self.fc_local(local_features_5)
        global_embed = self.fc_global(global_features_expanded)

        # 2. 将嵌入向量对位元素相乘（多尺度融合）
        fused_embed_1 = local_embed_1 * global_embed
        fused_embed_3 = local_embed_3 * global_embed
        fused_embed_5 = local_embed_5 * global_embed

        # 3. 将相乘后的向量送入全连接层，计算归一化后的权重分数
        weight_scores_1 = self.fc_weight(fused_embed_1)
        weight_scores_3 = self.fc_weight(fused_embed_3)
        weight_scores_5 = self.fc_weight(fused_embed_5)

        # 4. 对权重分数施以 Softmax 激活函数
        weight_scores_1 = torch.softmax(weight_scores_1, dim=1)
        weight_scores_3 = torch.softmax(weight_scores_3, dim=1)
        weight_scores_5 = torch.softmax(weight_scores_5, dim=1)

        # 5. 将 Softmax 后的权重分数点乘局部特征向量，得到加权后的向量
        weighted_local_features_1 = local_features_1 * weight_scores_1
        weighted_local_features_3 = local_features_3 * weight_scores_3
        weighted_local_features_5 = local_features_5 * weight_scores_5

        # 6. 将加权后的多尺度局部特征聚合为全局特征
        aggregated_global_features_v_1 = torch.sum(weighted_local_features_1, dim=1)
        aggregated_global_features_v_3 = torch.sum(weighted_local_features_3, dim=1)
        aggregated_global_features_v_5 = torch.sum(weighted_local_features_5, dim=1)

        # 7. 将多尺度的全局特征进行融合
        aggregated_global_features_v = torch.cat(
            [aggregated_global_features_v_1, aggregated_global_features_v_3, aggregated_global_features_v_5], dim=1
        )
        aggregated_global_features_v = self.vision_fc(aggregated_global_features_v)

        # 为可视化准备多尺度特征图（修复部分）
        self.multiscale_attention_maps = []

        # 对每个尺度的特征计算注意力图
        for features in [local_features_1, local_features_3, local_features_5]:
            # 计算每个patch的重要性（通过L2范数）
            B, N, C = features.shape

            # 计算每个patch的特征范数
            importance = torch.norm(features, dim=-1)  # [B, N]

            # 重塑为2D网格（假设N是完全平方数）
            H = int(math.sqrt(N))
            if H * H == N:
                importance_2d = importance.view(B, H, H)
                # 取第一个batch并转换为numpy
                self.multiscale_attention_maps.append(importance_2d[0].cpu().detach().numpy())
            else:
                # 如果不是完全平方数，使用简单的一维表示
                self.multiscale_attention_maps.append(importance[0].cpu().detach().numpy())

        return img_feats, aggregated_global_features_v

    def get_multiscale_attention_maps(self):
        """获取多尺度注意力图"""
        return self.multiscale_attention_maps

    def freeze_backbone(self):
        for param in self.visual_encoder.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.visual_encoder.parameters():
            param.requires_grad = True


# Language Model with BERT backbone
class EncoderText_BERT(nn.Module):
    def __init__(self, opt):
        super(EncoderText_BERT, self).__init__()

        self.opt = opt
        self.embed_size = opt.embed_size
        
        # self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        # self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        #self.tokenizer = BertTokenizer.from_pretrained(opt.bert_path)

        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert = BertModel.from_pretrained('bert-base-uncased')

        #self.bert = BertModel.from_pretrained(opt.bert_path)
        
        if opt.embed_size == self.bert.config.hidden_size:
            self.fc = nn.Identity()
        else:
            self.fc = nn.Linear(self.bert.config.hidden_size, opt.embed_size)

        # 全连接层：用于生成嵌入向量
        self.fc_local = nn.Linear(opt.embed_size, opt.embed_size)
        self.fc_global = nn.Linear(opt.embed_size, opt.embed_size)

        # 全连接层：用于计算权重分数
        self.fc_weight = nn.Linear(opt.embed_size, 1)

    def forward(self, x, lengths):
        # Embed word ids to vectors
        bert_attention_mask = (x != 0).float()

        # all hidden features, D=768 in bert-base model
        bert_outputs = self.bert(input_ids=x, attention_mask=bert_attention_mask, output_hidden_states=True)
        bert_emb = bert_outputs.last_hidden_state  # B x N x D

        # B x N x embed_size
        cap_emb = self.fc(bert_emb)

        # Extract local and global features
        local_features = bert_outputs.hidden_states[1]  # 第1层的输出 (B, N, D)
        global_features = bert_outputs.last_hidden_state[:, 0, :]  # [CLS] token (B, D)

        # 维度变换
        local_features = self.fc(local_features)  # (B, N, embed_size)
        global_features = self.fc(global_features)  # (B, embed_size)

        # 将全局特征扩展为与局部特征相同的形状
        global_features_expanded = global_features.unsqueeze(1).expand(-1, local_features.size(1),
                                                                       -1)  # (B, N, embed_size)

        # 1. 将全局特征和局部特征分别经过全连接层得到嵌入向量
        local_embed = self.fc_local(local_features)  # (B, N, embed_size)
        global_embed = self.fc_global(global_features_expanded)  # (B, N, embed_size)

        # 2. 将嵌入向量对位元素相乘
        fused_embed = local_embed * global_embed  # (B, N, embed_size)

        # 3. 将相乘后的向量送入全连接层，计算归一化后的权重分数
        weight_scores = self.fc_weight(fused_embed)  # (B, N, 1)

        # 4. 对权重分数施以 Softmax 激活函数
        weight_scores = torch.softmax(weight_scores, dim=1)  # (B, N, 1)

        # 5. 将 Softmax 后的权重分数点乘局部特征向量，得到加权后的向量
        weighted_local_features = local_features * weight_scores  # (B, N, embed_size)

        # 6. 将加权后的局部特征聚合为全局特征
        aggregated_global_features_t = torch.sum(weighted_local_features, dim=1)  # (B, embed_size)

        # 返回局部特征和全局特征
        return cap_emb, aggregated_global_features_t

    def freeze_backbone(self):
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.bert.parameters():  
            param.requires_grad = True



if __name__ == '__main__':

    pass
