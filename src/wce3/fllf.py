"""Vectorised Fast Local Laplacian Filter (Aubry et al. 2014).

Exact local-Laplacian construction: for each of N=16 reference levels the
*input* is remapped and its full Gaussian/Laplacian pyramid is built; the
coefficient at level l is selected by linearly interpolating between the two
neighbouring references of the level-l Gaussian value.  beta is fixed to 1.0
so large gradients are preserved (no halo).  alpha=1 is an exact identity.
"""
import torch
import torch.nn.functional as F


def _gauss_kernel(device, sigma=1.0, ksize=5):
    x = torch.arange(ksize, device=device, dtype=torch.float32) - ksize // 2
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _blur(x, k):
    c = x.shape[1]
    kx = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    p = k.numel() // 2
    x = F.conv2d(x, kx, padding=(p, 0), groups=c)
    return F.conv2d(x, ky, padding=(0, p), groups=c)


def _down(x, k):
    return _blur(x, k)[:, :, ::2, ::2]


def _up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _pyramid(x, k, levels):
    gp = [x]
    for _ in range(levels - 1):
        gp.append(_down(gp[-1], k))
    return gp


def _coeffs(gp, k):
    return [gp[l] - _up(gp[l + 1], gp[l].shape[-2:]) for l in range(len(gp) - 1)]


def remap(i, g0, sigma_r, alpha, beta=1.0):
    d = i - g0
    ad = d.abs().clamp_min(1e-8)
    inside = ad <= sigma_r
    f_in = sigma_r * (ad / sigma_r).clamp_min(1e-8) ** alpha
    f_out = beta * (ad - sigma_r) + sigma_r
    f = torch.where(inside, f_in, f_out)
    return g0 + torch.sign(d) * f


def fllf(x, alpha=0.5, sigma_r=0.1, beta=1.0, levels=5, nref=16,
         pyramid_sigma=1.0):
    k = _gauss_kernel(x.device, pyramid_sigma, 5)
    gp_i = _pyramid(x, k, levels)
    orig = _coeffs(gp_i, k)

    refs = torch.linspace(0, 1, nref, device=x.device)
    dg = 1.0 / (nref - 1)
    num = [torch.zeros_like(c) for c in orig]
    den = [torch.zeros_like(c) for c in orig]

    for g in refs:
        R = remap(x, g, sigma_r, alpha, beta)
        gp_r = _pyramid(R, k, levels)
        cr = _coeffs(gp_r, k)
        for l in range(levels - 1):
            w = (1.0 - (gp_i[l] - g).abs() / dg).clamp_min(0.0)
            num[l] = num[l] + w * cr[l]
            den[l] = den[l] + w

    new = [num[l] / (den[l] + 1e-6) for l in range(levels - 1)]
    resid = [new[l] - orig[l] for l in range(levels - 1)]

    rec = torch.zeros_like(gp_i[-1])
    for l in reversed(range(levels - 1)):
        rec = _up(rec, gp_i[l].shape[-2:]) + resid[l]
    return x + rec
