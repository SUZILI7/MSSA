import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8  # epsilon
MASK = -1  # padding value

def vha_coding(imgs, caps, img_lens, cap_lens):
    max_r, max_w = int(img_lens.max()), int(cap_lens.max())
    sims = get_fgsims(imgs, caps)[:, :, :max_r, :max_w]
    mask = get_fgmask(img_lens, cap_lens)
    sims = sims.masked_fill(mask == 0, MASK)
    sims = sims.max(dim=-2)[0]
    return sims

def lse_pooling(sims, temperature=0.1):
    assert len(sims.shape) == 3
    sims[sims == MASK] = -torch.inf
    sims = torch.logsumexp(sims / temperature, dim=-1)
    return sims

def get_fgsims(imgs, caps):
    bi, n_r, embi = imgs.shape
    bc, n_w, embc = caps.shape
    imgs = imgs.reshape(bi * n_r, embi)
    caps = caps.reshape(bc * n_w, embc).t()
    sims = torch.matmul(imgs, caps)
    sims = sims.reshape(bi, n_r, bc, n_w).permute(0, 2, 1, 3)
    return sims

def get_fgmask(img_lens, cap_lens):
    bi = img_lens.shape[0]
    bc = cap_lens.shape[0]
    max_r = int(img_lens.max())
    max_w = int(cap_lens.max())

    mask_i = torch.arange(max_r).expand(bi, max_r).to(img_lens.device)
    mask_i = (mask_i < img_lens.long().unsqueeze(dim=1)).float().unsqueeze(-1).to(img_lens.device)
    mask_i = mask_i.reshape(bi * max_r, 1)

    mask_c = torch.arange(max_w).expand(bc, max_w).to(cap_lens.device)
    mask_c = (mask_c < cap_lens.long().unsqueeze(dim=1)).float().unsqueeze(-1).to(cap_lens.device)
    mask_c = mask_c.reshape(bc * max_w, 1).t()

    mask = torch.matmul(mask_i, mask_c).reshape(bi, max_r, bc, max_w).permute(0, 2, 1, 3)
    return mask