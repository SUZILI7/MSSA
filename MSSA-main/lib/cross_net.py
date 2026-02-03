import torch
import torch.nn.functional as F
import math
import torch.nn as nn

import matplotlib.pyplot as plt
#import seaborn as sns
import cv2
import numpy as np
from PIL import Image

from lib.xttn import mask_xattn_one_text

from lib.coding import vha_coding, lse_pooling

from torch.nn.functional import cosine_similarity


def is_sqr(n):
    a = int(math.sqrt(n))
    return a * a == n


class TokenSparse(nn.Module):
    def __init__(self, embed_dim=512, base_sparse_ratio=0.6, min_keep=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.base_sparse_ratio = base_sparse_ratio
        self.min_keep = min_keep

        # 添加用于保存中间数据的属性
        self.last_attention_maps = None  # 保存注意力图
        self.last_sparse_mask = None  # 保存稀疏掩码
        self.last_selected_tokens = None  # 保存选择的token

        # 简化动态比例预测器（单层轻量设计）
        self.ratio_predictor = nn.Sequential(
            nn.Linear(embed_dim, 1),  # 移除中间层，减少计算
            nn.Sigmoid()
        )

        # 注意力权重参数（直接用参数控制，移除sigmoid计算）
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # 移除冗余的non_token_proj，改用轻量特征增强
        self.non_token_scale = nn.Parameter(torch.tensor(1.0))  # 缩放因子替代投影层

        # 添加用于保存中间数据的属性
        self.visualization_data = {
            'attention_maps': [],
            'sparse_masks': [],
            'selected_tokens': [],
            'complexity_scores': []
        }


    def forward(self, tokens, attention_x, attention_y, global_feat=None):
        B_v, L_v, C = tokens.size()

        # 1. 高效动态比例计算（简化逻辑，减少激活和线性层计算）
        if global_feat is not None and self.training:
            # 轻量预测：直接映射全局特征到比例偏移
            ratio_offset = self.ratio_predictor(global_feat).squeeze(-1)  # (B_v,)
            dynamic_ratio = self.base_sparse_ratio + (ratio_offset - 0.5) * 0.1  # 缩小调整范围，更稳定
            dynamic_ratio = torch.clamp(dynamic_ratio, 0.2, 0.8)
        else:
            dynamic_ratio = torch.full((B_v,), self.base_sparse_ratio, device=tokens.device)

        # 2. 计算保留数量（向量化操作，避免循环）
        num_keep_token = torch.ceil(dynamic_ratio * L_v).long()
        num_keep_token = torch.max(num_keep_token, torch.tensor(self.min_keep, device=tokens.device))
        max_keep = num_keep_token.max()  # 全局最大保留数，统一维度

        # 3. 注意力融合（移除sigmoid，直接用参数加权，减少计算）
        # alpha约束在[0,1]，通过初始化和训练保证，避免激活函数开销
        score = self.alpha * attention_x + (1 - self.alpha) * attention_y

        # 保存注意力图用于可视化
        self.last_attention_map = score.clone().detach().cpu().numpy()

        # 4. 令牌筛选（优化排序和索引操作）
        score_sort, score_index = torch.sort(score, dim=1, descending=True)
        keep_policy = score_index[:, :max_keep]  # 取前max_keep个索引

        # 5. 掩码生成（向量化操作替代循环，核心优化）
        # 生成批次内每个样本的有效保留范围掩码
        range_mask = torch.arange(max_keep, device=tokens.device).unsqueeze(0)  # (1, max_keep)
        valid_mask = range_mask < num_keep_token.unsqueeze(1)  # (B_v, max_keep)：标记有效保留位置
        # 生成score_mask（向量化散射）
        score_mask = torch.zeros(B_v, L_v, device=tokens.device)
        flat_keep = keep_policy.masked_select(valid_mask)  # 只保留有效索引
        flat_indices = torch.where(valid_mask)[0]  # 对应的批次索引
        score_mask[flat_indices, flat_keep] = 1.0  # 一次性填充有效掩码

        # 6. 保留令牌选择（简化gather操作）
        select_tokens = torch.gather(tokens, dim=1, index=keep_policy.unsqueeze(-1).expand(-1, -1, C))
        select_tokens = select_tokens * valid_mask.unsqueeze(-1)  # 无效位置置零，替代截断

        # 7. 融合令牌生成（轻量化处理）
        # 非保留令牌索引（直接取max_keep之后的部分）
        non_keep_policy = score_index[:, max_keep:]
        non_tokens = torch.gather(tokens, dim=1, index=non_keep_policy.unsqueeze(-1).expand(-1, -1, C))
        # 轻量增强：缩放代替投影层，减少计算
        non_tokens = non_tokens * self.non_token_scale

        # 权重计算（复用排序结果，减少softmax维度）
        non_keep_score = score_sort[:, max_keep:]
        non_keep_score = F.softmax(non_keep_score, dim=1).unsqueeze(-1)
        extra_token = torch.sum(non_tokens * non_keep_score, dim=1, keepdim=True)

        # 保存注意力图用于可视化
        self.visualization_data['attention_maps'].append({
            'self': attention_x.cpu().detach().numpy(),
            'cross': attention_y.cpu().detach().numpy(),
            'fused': score.cpu().detach().numpy()
        })

        # 保存稀疏掩码
        self.visualization_data['sparse_masks'].append(score_mask.cpu().detach().numpy())

        # 保存动态比例
        if global_feat is not None:
            self.visualization_data['dynamic_ratios'] = dynamic_ratio.cpu().detach().numpy()

        return select_tokens, extra_token, score_mask

    def get_visualization_data(self):
        return self.visualization_data

    def clear_visualization_data(self):
        self.visualization_data = {
            'attention_maps': [],
            'sparse_masks': [],
            'selected_tokens': [],
            'complexity_scores': []
        }

# dim_ratio affect GPU memory 这个模块的目的是实现对输入令牌（tokens）的聚合处理，即通过学习一组权重矩阵来聚合令牌的特征
# 这个模块的设计目的是在处理图像-文本匹配任务时，通过聚合重要的令牌特征来增强模型的性能。
# 通过学习权重矩阵，模型可以动态地选择哪些特征是重要的，并将它们结合起来，以提高图像-文本匹配的准确性。
# 参数：输入tokens的嵌入维度，默认值512 / 聚合后保留的tokens数量，默认值为0.2 / 中间层的隐藏维度
class TokenAggregation(nn.Module):
    def __init__(self, dim=512, keeped_patches=64, dim_ratio=0.2):
        super().__init__()

        # 计算出隐藏维度hidden_dim，用于中间层的线性变换
        hidden_dim = int(dim * dim_ratio)

        # 定义了一个nn.Sequential容器self.weight，它包含了一系列的层
        self.weight = nn.Sequential(
            nn.LayerNorm(dim),  # 对输入的特征进行层归一化，确保输入数据在不同样本之间具有相似的分布，有助于模型的训练和收敛
            nn.Linear(dim, hidden_dim),  # 将输入维度dim的特征映射到隐藏维度hidden_dim，这是一个全连接层。
            nn.GELU(),  # 激活函数 GELU（Gaussian Error Linear Unit），它在模型中引入了非线性因素，增加了模型的表达能力
            nn.Linear(hidden_dim, keeped_patches)  # 将隐藏维度hidden_dim再次映射到keeped_patches维度，用于生成与要保留的补丁数量相关的权重
        )

        # 一个可学习的缩放参数，形状为 (1, 1, 1)，用于调整权重的幅度
        self.scale = nn.Parameter(torch.ones(1, 1, 1))

    # 输入的 tokens，形状为 (B, N, C)，其中 B 是批次大小，N 是 tokens 数量，C 是每个 token 的嵌入维度
    # 一个可选的 mask，形状为 (B, N)，表示哪些 tokens 需要保留。如果提供，则会在计算权重时强制保留这些 tokens
    def forward(self, x, keep_policy=None):
        # (B, N, C) -> (B, N, N_s) 输入 x 通过 self.weight 映射到权重矩阵 weight，形状为 (B, N, N_s)，其中 N_s 是 keeped_patches（要保留的 tokens 数量）
        weight = self.weight(x)

        #  (B, N, N_s) -> (B, N_s, N) 对权重矩阵进行转置，得到形状 (B, N_s, N)，并乘以缩放参数 self.scale
        weight = weight.transpose(2, 1) * self.scale

        if keep_policy is not None:
            # keep_policy (B, N) -> (B, 1, N)
            keep_policy = keep_policy.unsqueeze(1)
            # increase a large number for mask patches
            weight = weight - (1 - keep_policy) * 1e10

        # learning a set of weight matrices
        weight = F.softmax(weight, dim=2)

        # (B, N_s, C)
        # multiply with patch features
        # 使用归一化的权重矩阵 weight 对输入 tokens x 进行加权求和，得到聚合后的 tokens，形状为 (B, N_s, C)
        x = torch.bmm(weight, x)

        return x


class CrossSparseAggrNet_v2(nn.Module):
    def __init__(self, opt=None):
        super().__init__()
        # 保留原有参数...
        self.opt = opt
        self.hidden_dim = opt.embed_size
        self.num_patches = opt.num_patches
        self.sparse_ratio = opt.sparse_ratio
        self.aggr_ratio = opt.aggr_ratio
        self.attention_weight = opt.attention_weight
        self.ratio_weight = opt.ratio_weight
        self.keeped_patches = int(self.num_patches * self.aggr_ratio * self.sparse_ratio)

        self.sparse_net = TokenSparse(
            embed_dim=self.hidden_dim,
            base_sparse_ratio=self.sparse_ratio,
            #sparse_ratio=self.sparse_ratio,
            min_keep=4
        )
        self.aggr_net = TokenAggregation(
            dim=self.hidden_dim,
            keeped_patches=self.keeped_patches,
        )

        # ##############################
        # 只需替换这一行
        self.fusion_attention = ComplexityGuidedFusion()  # 替换原来的 fusion_attention

        # 添加可视化数据容器
        self.visualization_data = {
            'sparse_data': [],
            'fusion_data': [],
            'multiscale_features': None
        }


    def forward(self, img_embs, cap_embs, cap_lens, vision_global_features, text_global_features):
        B_v, L_v, C = img_embs.shape
        B_t = len(cap_lens)

        # 特征归一化
        img_embs_norm = F.normalize(img_embs, dim=-1)
        cap_embs_norm = F.normalize(cap_embs, dim=-1)

        self.has_cls_token = False if is_sqr(img_embs.shape[1]) else True
        if self.has_cls_token:
            img_cls_emb = img_embs[:, 0:1, :]
            img_spatial_embs = img_embs[:, 1:, :]
            img_spatial_embs_norm = img_embs_norm[:, 1:, :]
        else:
            img_spatial_embs = img_embs
            img_spatial_embs_norm = img_embs_norm

        # 图像自注意力计算
        with torch.no_grad():
            img_spatial_glo_norm = F.normalize(img_spatial_embs.mean(dim=1, keepdim=True), dim=-1)
            img_spatial_self_attention = (img_spatial_glo_norm * img_spatial_embs_norm).sum(dim=-1)

        # ############## 关键修复点 ##############
        # 全局相似度矩阵提前计算（只在批次大小匹配时）
        vision_global = F.normalize(vision_global_features, p=2, dim=-1)  # (B_v, C)
        text_global = F.normalize(text_global_features, p=2, dim=-1)  # (B_t, C)

        improve_sims = []
        score_mask_all = []

        # 清空前一次的数据
        self.sparse_net.clear_visualization_data()
        self.fusion_attention.clear_visualization_data()

        # 遍历文本
        for i in range(B_t):
            n_word = cap_lens[i]
            cap_i = cap_embs[i, :n_word, :]
            cap_i_expand = cap_embs_norm[i, :n_word, :].unsqueeze(0).repeat(B_v, 1, 1)

            # 文本-图像交叉注意力
            with torch.no_grad():
                cap_i_glo = F.normalize(cap_i.mean(0, keepdim=True).unsqueeze(0), dim=-1)
                img_spatial_cap_i_attention = (cap_i_glo * img_spatial_embs_norm).sum(dim=-1)

            # 稀疏化与聚合
            select_tokens, extra_token, score_mask = self.sparse_net(
                tokens=img_spatial_embs,
                attention_x=img_spatial_self_attention,
                attention_y=img_spatial_cap_i_attention,
            )

            # 保存稀疏化数据
            self.visualization_data['sparse_data'].append({
                'attention_scores': self.sparse_net.visualization_data['attention_maps'][-1],
                'sparse_mask': self.sparse_net.visualization_data['sparse_masks'][-1],
                'selected_count': int(score_mask.sum().item())
            })

            aggr_tokens = self.aggr_net(select_tokens)
            keep_spatial_tokens = torch.cat([aggr_tokens, extra_token], dim=1)
            select_tokens = torch.cat((img_cls_emb, keep_spatial_tokens),
                                      dim=1) if self.has_cls_token else keep_spatial_tokens
            select_tokens = F.normalize(select_tokens, dim=-1)

            # 计算局部相似度
            select_tokens_len = (select_tokens != 0).any(dim=-1).sum(dim=-1)
            cap_i_expand_len = (cap_i_expand != 0).any(dim=-1).sum(dim=-1)
            sim = vha_coding(select_tokens, cap_i_expand, select_tokens_len, cap_i_expand_len)
            sim_one_text = lse_pooling(sim)
            local_sim = sim_one_text.mean(dim=1, keepdim=True)  # (B_v, 1)

            # local_sim = mask_xattn_one_text(img_embs=select_tokens,
            #                                    cap_i_expand=cap_i_expand,
            #                                    )

            # ############## 核心修复 ##############
            # 为每个文本单独计算全局相似度（避免批次不匹配）
            # vision_global: (B_v, C), text_global[i]: (C,)
            global_sim = torch.matmul(vision_global, text_global[i:i + 1].t())  # (B_v, 1)

            # 只需修改这一行的调用方式
            current_cap_len = torch.tensor([n_word], device=cap_embs.device)
            fusion_result = self.fusion_attention(
                local_sim,
                global_sim,
                cap_embs[i:i + 1],
                #cap_lens[i:i + 1],
                current_cap_len,  # 使用张量格式
                max(cap_lens)
            )

            # 保存融合数据
            if i < len(self.fusion_attention.visualization_data['complexity_scores']):
                self.visualization_data['fusion_data'].append({
                    'complexity': self.fusion_attention.visualization_data['complexity_scores'][i],
                    'local_weight': self.fusion_attention.visualization_data['local_weights'][i],
                    'global_weight': self.fusion_attention.visualization_data['global_weights'][i],
                    'fusion_sim': self.fusion_attention.visualization_data['fusion_weights'][i]
                })

            #fusion_sim = local_sim * 0.4 + global_sim * 0.6

            improve_sims.append(fusion_result)
            score_mask_all.append(score_mask)

        improve_sims = torch.cat(improve_sims, dim=1)
        score_mask_all = torch.stack(score_mask_all, dim=0)


        if self.training:
            return improve_sims, score_mask_all
        else:
            return improve_sims

    def get_visualization_data(self):
        """获取所有可视化数据"""
        return {
            'sparse_data': self.visualization_data['sparse_data'],
            'fusion_data': self.visualization_data['fusion_data'],
            'attention_weights': self.fusion_attention.visualization_data['local_weights'],
            'complexity_scores': self.fusion_attention.visualization_data['complexity_scores'],
            'sparse_masks': self.sparse_net.visualization_data['sparse_masks']
        }

    def clear_visualization_data(self):
        self.visualization_data = {
            'sparse_data': [],
            'fusion_data': [],
            'multiscale_features': None
        }



class InterpretableComplexity(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, cap_emb, cap_len, max_len):
        batch_size = cap_emb.size(0)

        complexities = []

        for i in range(batch_size):
            n_word = cap_len[i].item()
            tokens = cap_emb[i, :n_word, :]

            # 维度1：相对长度（分段映射）
            if n_word < 5:
                len_score = 0.2
            elif n_word < 10:
                len_score = 0.4
            elif n_word < 20:
                len_score = 0.6
            else:
                len_score = 0.8

            # 维度2：语义密度（改进的unique ratio）
            tokens_norm = F.normalize(tokens, dim=-1)
            sim_matrix = torch.mm(tokens_norm, tokens_norm.t())

            # 使用余弦相似度 > 0.9 视为相似
            unique_mask = torch.ones(n_word, device=tokens.device)
            for j in range(1, n_word):
                if sim_matrix[j, :j].max() > 0.9:
                    unique_mask[j] = 0

            unique_ratio = unique_mask.sum() / n_word

            # 维度3：词汇多样性（基于方差）
            token_variance = tokens.var(dim=0).mean()
            diversity_score = torch.sigmoid(token_variance - 0.5)

            # 自适应组合
            if n_word < 10:
                complexity = 0.3 * len_score + 0.5 * unique_ratio + 0.2 * diversity_score.item()
            else:
                complexity = 0.4 * len_score + 0.3 * unique_ratio + 0.3 * diversity_score.item()

            complexities.append(complexity)

        return torch.tensor(complexities, device=cap_emb.device).unsqueeze(1)

class ComplexityGuidedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.complexity_analyzer = InterpretableComplexity()

        # 融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # 保存中间结果
        self.visualization_data = {
            'complexity_scores': [],
            'local_weights': [],
            'global_weights': [],
            'fusion_weights': []
        }

    def forward(self, local_sim, global_sim, cap_emb, cap_len, max_len):
        # local_sim: [B_v, 1]  (128个图像)
        # global_sim: [B_v, 1] (128个图像)
        # cap_emb: [1, N_t, D] (1个文本)

        B_v = local_sim.size(0)

        # 计算复杂度 (返回标量或 [1, 1])
        complexity_score = self.complexity_analyzer(cap_emb, cap_len, max_len)

        # 扩展复杂度到所有图像 [B_v, 1]
        complexity_score = complexity_score.expand(B_v, 1)

        # 构造融合特征 [B_v, 3]
        fusion_input = torch.cat([
            local_sim,
            global_sim,
            complexity_score
        ], dim=-1)

        # 计算局部权重 [B_v, 1]
        local_weight = self.fusion_net(fusion_input)

        # 添加复杂度的直接影响
        complexity_bias = complexity_score * 0.2
        adjusted_weight = (local_weight + complexity_bias).clamp(0, 1)

        # 融合
        fusion_sim = adjusted_weight * local_sim + (1 - adjusted_weight) * global_sim

        # 保存复杂度分数
        self.visualization_data['complexity_scores'].append(
            complexity_score.cpu().detach().numpy()
        )

        # 保存权重
        self.visualization_data['local_weights'].append(
            adjusted_weight.cpu().detach().numpy()
        )
        self.visualization_data['global_weights'].append(
            (1 - adjusted_weight).cpu().detach().numpy()
        )
        self.visualization_data['fusion_weights'].append(
            fusion_sim.cpu().detach().numpy()
        )

        # 关键修改：返回更多中间结果
        return fusion_sim

    def get_visualization_data(self):
        return self.visualization_data

    def clear_visualization_data(self):
        self.visualization_data = {
            'complexity_scores': [],
            'local_weights': [],
            'global_weights': [],
            'fusion_weights': []
        }

if __name__ == '__main__':
    pass