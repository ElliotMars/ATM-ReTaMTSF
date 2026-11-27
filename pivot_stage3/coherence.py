"""Pair-masked Welch magnitude-squared coherence of historical channels."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def coherence(x, mask, segment=None, min_segments=3):
    x = x.float().transpose(1, 2)
    mask = mask.transpose(1, 2) & x.isfinite()
    length = x.size(-1)
    segment = segment or (8 if length <= 32 else min(64, length // 2))
    if segment < 4 or length < segment:
        empty = x.new_zeros(x.shape[:2] + (x.size(1),))
        return empty, empty.bool()
    stride = segment // 2
    frames = torch.where(mask, x, 0).unfold(-1, segment, stride)
    observed = mask.unfold(-1, segment, stride).all(-1)
    centered = frames - frames.mean(-1, keepdim=True)
    power = centered.square().mean(-1, keepdim=True)
    observed = observed & (power[..., 0] > 1e-12)
    centered = centered / power.clamp_min(1e-12).sqrt()
    window = torch.hann_window(segment, device=x.device)
    fft = torch.fft.rfft(centered * window)[..., 1:]
    fft = fft * observed[..., None]
    # The two autospectra use exactly the same intersecting segments as CPSD.
    overlap = observed.float() @ observed.float().transpose(-1, -2)
    cpsd = torch.einsum('bisf,bjsf->bijf', fft.conj(), fft)
    apsd = torch.einsum('bisf,bjs->bijf', fft.abs().square(), observed.float())
    denominator = apsd * apsd.transpose(1, 2)
    valid_frequency = denominator > 1e-10
    ratio = cpsd.abs().square() / denominator.clamp_min(1e-10)
    count = valid_frequency.sum(-1)
    score = torch.where(valid_frequency, ratio.clamp(0, 1), 0).sum(-1) / count.clamp_min(1)
    return score, (overlap >= min_segments) & (count >= 2)


@torch.no_grad()
def select(x, mask, method='coherence', top_k=4, generator=None):
    if method == 'coherence':
        score, allowed = coherence(x, mask)
    else:
        values = torch.where(mask, x.float(), 0)
        centered = torch.where(mask, values - values.sum(1, keepdim=True) /
                               mask.sum(1, keepdim=True).clamp_min(1), 0).transpose(1, 2)
        normal = F.normalize(centered, dim=-1)
        valid = centered.square().sum(-1) > 1e-12
        allowed = valid[:, :, None] & valid[:, None, :]
        score = normal @ normal.transpose(1, 2)
        if method == 'stage2':
            amplitude = F.normalize(torch.fft.rfft(centered).abs(), dim=-1)
            score = (score + amplitude @ amplitude.transpose(1, 2)) / 2
        elif method == 'random':
            # A stable, seeded channel permutation independent of batch ordering.
            perm = torch.randperm(x.size(-1), generator=generator)
            score = perm.to(x.device).float().expand_as(score)
        elif method == 'none':
            allowed = torch.zeros_like(allowed)
        elif method != 'pearson':
            raise ValueError(method)
    allowed = allowed & ~torch.eye(x.size(-1), dtype=torch.bool, device=x.device)
    ids = torch.argsort(score.masked_fill(~allowed, -torch.inf), stable=True, descending=True)
    ids = ids[..., :min(top_k, x.size(-1) - 1)]
    return ids, allowed.gather(-1, ids), score.gather(-1, ids)
