import torch
import torch.nn as nn
import torch.nn.functional as F


def pos_neg_mask(labels):
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) 
    neg_mask = labels.unsqueeze(0) != labels.unsqueeze(1)
    return pos_mask, neg_mask


def get_sim(images, captions):     
    similarities = images.mm(captions.t())   
    return similarities


def loss_select(opt, loss_type='vse'):

    if loss_type == 'vse':
        # default loss
        criterion = ContrastiveLoss(opt=opt, margin=opt.margin, max_violation=opt.max_violation)
    elif loss_type == 'trip':
        criterion = TripletLoss(opt=opt)
    else:
        raise ValueError('Invalid loss {}'.format(loss_type))
    
    return criterion

#这个类实现了一个用于度量学习的对比损失函数（Contrastive Loss），用于学习图像和文本之间的相似度
# class ContrastiveLoss(nn.Module):
#
#     def __init__(self, opt, margin=0.2, max_violation=False):
#         super(ContrastiveLoss, self).__init__()
#         self.opt = opt
#         self.margin = margin
#         self.max_violation = max_violation
#         self.mask_repeat = True
#
#         self.false_hard = []
#
#     def max_violation_on(self):
#         self.max_violation = True
#
#     def max_violation_off(self):
#         self.max_violation = False
#
#     def forward(self, im, s, img_ids=None, scores=None):
#
#         # compute image-sentence score matrix 计算图像句子分数矩阵
#         if scores is None:
#             scores = get_sim(im, s)
#
#         diagonal = scores.diag().view(im.size(0), 1)
#         d1 = diagonal.expand_as(scores)
#         d2 = diagonal.t().expand_as(scores)
#
#         # compare every diagonal score to scores in its column 将每个对角线上的分数与其所在列的分数进行比较
#         # caption retrieval, i->t 标题检索 图像到文本
#         cost_s = (self.margin + scores - d1).clamp(min=0)
#
#         # compare every diagonal score to scores in its row 将每个对角线上的得分与所在行的得分进行比较
#         # image retrieval t->i 图像检索 文本到图像
#         cost_im = (self.margin + scores - d2).clamp(min=0)
#
#         # clear diagonals
#         if not self.mask_repeat:
#             mask = torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
#         else:
#             mask = (img_ids.unsqueeze(1) == img_ids.unsqueeze(0))
#             # repeat = len(img_ids) - len(torch.unique(img_ids))
#
#         cost_s = cost_s.masked_fill_(mask, 0)
#         cost_im = cost_im.masked_fill_(mask, 0)
#
#         # keep the maximum violating negative for each query
#         if self.max_violation:
#             cost_s, idx_s = cost_s.max(1)
#             cost_im, idx_im = cost_im.max(0)
#
#         loss = cost_s.sum() + cost_im.sum()
#
#         return loss

class ContrastiveLoss(nn.Module):
    def __init__(self, opt, margin=0.2, max_violation=False):
        super(ContrastiveLoss, self).__init__()
        self.opt = opt
        self.margin = margin
        self.max_violation = max_violation
        self.mask_repeat = True
        self.false_hard = []

    def max_violation_on(self):
        self.max_violation = True

    def max_violation_off(self):
        self.max_violation = False

    def forward(self, im, s, img_ids=None, scores=None):
        # compute image-sentence score matrix
        if scores is None:
            scores = get_sim(im, s)

        # 修复：确保scores是2D张量
        if isinstance(scores, list):
            scores = torch.cat(scores, dim=1)

        # 确保scores是正确形状的2D张量
        if scores.dim() == 1:
            scores = scores.unsqueeze(0)
        elif scores.dim() > 2:
            scores = scores.view(scores.size(0), -1)

        # 检查形状是否匹配
        batch_size = im.size(0)
        if scores.size(0) != batch_size or scores.size(1) != batch_size:
            raise ValueError(f"Score matrix shape {scores.shape} doesn't match batch size {batch_size}")

        # 现在安全调用diag()
        diagonal = scores.diag().view(batch_size, 1)
        d1 = diagonal.expand_as(scores)
        d2 = diagonal.t().expand_as(scores)

        # compare every diagonal score to scores in its column
        cost_s = (self.margin + scores - d1).clamp(min=0)

        # compare every diagonal score to scores in its row
        cost_im = (self.margin + scores - d2).clamp(min=0)

        # clear diagonals
        if not self.mask_repeat:
            mask = torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
        else:
            mask = (img_ids.unsqueeze(1) == img_ids.unsqueeze(0))

        cost_s = cost_s.masked_fill_(mask, 0)
        cost_im = cost_im.masked_fill_(mask, 0)

        # keep the maximum violating negative for each query
        if self.max_violation:
            cost_s, idx_s = cost_s.max(1)
            cost_im, idx_im = cost_im.max(0)

        loss = cost_s.sum() + cost_im.sum()

        return loss


# Triplet loss + Distance Weight Miner
#这个类实现了一个用于度量学习的三元组损失函数（Triplet Loss），用于学习图像和文本之间的相似度
class TripletLoss(nn.Module):

    def __init__(self, opt=None, margin=0.2, ):
        super().__init__()

        self.opt = opt
        self.margin = margin    #三元组损失中的边界值，用于硬负样本挖掘
        
        self.cut_off = 0.5  #用于计算距离权重的参数，其中 cut_off 是距离的截断值，d 是嵌入的维度
        self.d = 512

        self.nonzero_loss_cutoff = 1.9 if opt.dataset == 'coco' else 1.7      
        
    def forward(self, im, s, img_ids, sim_mat=None):    #图像的嵌入表示/文本的嵌入表示/图像的 ID，用于确定正样本对/图像和文本之间的相似度矩阵（可选）

        if sim_mat is None:
            sim_mat = get_sim(im, s)    #计算相似度矩阵

        pos_mask, neg_mask = pos_neg_mask(img_ids)  #调用 pos_neg_mask 函数，根据图像 ID 生成正样本掩码（pos_mask）和负样本掩码（neg_mask）。这些掩码用于从相似度矩阵中选择正样本和负样本

        loss_im = self.loss_forward(sim_mat, pos_mask, neg_mask)    #调用 loss_forward 方法，分别计算图像到文本（loss_im）和文本到图像（loss_s）的三元组损失。这是通过传入相似度矩阵和相应的掩码来完成的
        loss_s = self.loss_forward(sim_mat.t(), pos_mask.t(), neg_mask.t())

        loss = loss_im + loss_s #合并

        return loss        

    def loss_forward(self, sim_mat, pos_mask, neg_mask): 

        pos_pair_idx = pos_mask.nonzero(as_tuple=False)
        anchor_idx = pos_pair_idx[:, 0]
        pos_idx = pos_pair_idx[:, 1]

        # distance-based weight 
        # This miner works well only with low dimensionality embeddings (e.g 64-dim) and L2-normalized distances. 
        # Check out UniformHistogramMiner for a miner that is roughly equivalent, 
        # but works with embeddings of any dimensionality and any distance metric.
        # from https://kevinmusgrave.github.io/pytorch-metric-learning/miners/

        # our dimension is 1024, belong to high dimensionality
        dist = (2 - 2 * sim_mat).sqrt()
        dist = dist.clamp(min=self.cut_off)

        log_weight = (2.0 - self.d) * dist.log() - ((self.d - 3.0) / 2.0) * (1.0 - 0.25 * (dist * dist)).log()
        inf_or_nan = torch.isinf(log_weight) | torch.isnan(log_weight)

        log_weight = log_weight * neg_mask  
        log_weight[inf_or_nan] = 0.      

        weight = (log_weight - log_weight.max(dim=1, keepdim=True)[0]).exp()
        weight = weight * (neg_mask * (dist < self.nonzero_loss_cutoff)).float() 
     
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-20)
        weight = weight[anchor_idx]

        try:
            neg_idx = torch.multinomial(weight, 1).squeeze(1)   
        except Exception:
            return torch.zeros([], requires_grad=True, device=sim_mat.device) 


        s_ap = sim_mat[anchor_idx, pos_idx]
        s_an = sim_mat[anchor_idx, neg_idx]  

        loss = F.relu(self.margin + s_an - s_ap) 
        loss = loss.sum() 

        return loss


if __name__ == '__main__':

    pass