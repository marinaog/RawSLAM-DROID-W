import math

import torch


def psnr_mu(img1, img2, mu=5000.0):
    """mu-law PSNR (Kalantari & Ramamoorthi 2017), mu=5000 by default.

    Applies T(x) = log1p(mu * x) / log1p(mu) to [0, 1] linear HDR tensors
    before computing PSNR, so errors in bright regions are compressed the
    same way the human eye perceives them.
    """
    denom = math.log1p(mu)
    t1 = torch.log1p(mu * img1) / denom
    t2 = torch.log1p(mu * img2) / denom
    mse_val = ((t1 - t2) ** 2).view(t1.shape[0], -1).mean(1, keepdim=True)
    return -10 * torch.log10(mse_val)
