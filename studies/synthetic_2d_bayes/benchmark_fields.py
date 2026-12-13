"""Ideal CPU velocity fields and paired endpoints. No model or external data."""
from itertools import product

import numpy as np
from scipy.special import ndtri

from ring_joint import quadrature, velocity

FIELDS = ("ring", "two_rings", "ellipse", "unequal_pair", "eight_modes", "grid9")
RADIAL = FIELDS[:2]


def inputs(name, seeds, size):
    if name not in FIELDS:
        raise ValueError(name)
    blocks = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if name in RADIAL:
            u = (np.arange(size)+rng.random(size))/size
            blocks.append(np.sqrt(-2*np.log1p(-u))[:, None])
        else:
            blocks.append(rng.standard_normal((size, 2)))
    return np.vstack(blocks)


def two_rings(x, t):
    # Equal radial noise and weights, so all likelihood normalizers cancel.
    c, s2, w = quadrature(96)
    r, t = x[:, :1], t[:, None]
    a = 1-t
    var = a*a + (.07*t)**2
    mean = np.array([1.2, 2.6])[:, None, None]
    residual = r*c - t*mean
    logits = -.5*(residual**2/var + (r/a)**2*s2)
    weights = np.exp(logits-logits.max(axis=(0, 2), keepdims=True))*w
    radial = c*(mean+(t*.07**2-a)*residual/var)-r*s2/a
    return ((weights*radial).sum(axis=(0, 2))/weights.sum(axis=(0, 2)))[:, None]


def mixture(centers, sigma, probs=None):
    # Conditional Gaussian mean, then posterior averaging over components.
    centers = np.asarray(centers)
    log_prior = 0. if probs is None else np.log(probs)

    def field(x, t):
        t = t[:, None]
        a = 1-t
        var = a*a+(t*sigma)**2
        logits = (t*(x @ centers.T) - .5*t*t*(centers**2).sum(1))/var + log_prior
        p = np.exp(logits-logits.max(axis=1, keepdims=True))
        mean = (p @ centers)/p.sum(axis=1, keepdims=True)
        return mean + (t*sigma**2-a)*(x-t*mean)/var
    return field


def field_for(name):
    if name == "ring":
        return lambda x, t: velocity(x[:, 0], t, 96)[:, None]
    if name == "two_rings":
        return two_rings
    if name == "ellipse":
        def ellipse(x, t):
            t = t[:, None]
            var = np.array([1.6, .35])**2
            return x*(t*var-(1-t))/((1-t)**2+t*t*var)
        return ellipse
    if name == "unequal_pair":
        return mixture([[-1.6, -.6], [1.2, .8]], .28, [.75, .25])
    if name == "eight_modes":
        angle = np.arange(8)*np.pi/4
        return mixture(2.2*np.stack((np.cos(angle), np.sin(angle)), axis=1), .08)
    if name == "grid9":
        return mixture(list(product((-1.6, 0., 1.6), repeat=2)), .18)
    raise ValueError(name)


def rk4(field, x, n):
    h = 1/n
    for i in range(n):
        t = np.full(len(x), i/n)
        a = field(x, t)
        b = field(x+h*a/2, t+h/2)
        c = field(x+h*b/2, t+h/2)
        d = field(x+h*c, t+h)
        x = x+h*(a+2*b+2*c+d)/6
    return x


def reference(name, x):
    if name in RADIAL:
        u = -np.expm1(-x*x/2)
        if name == "ring":
            return 2+.08*ndtri(u), 0.
        # The split lies ten standard deviations from each component mean.
        return np.where(u < .5, 1.2, 2.6)+.07*ndtri((2*u) % 1), 0.
    if name == "ellipse":
        return x*np.array([1.6, .35]), 0.
    field = field_for(name)
    coarse, fine = rk4(field, x, 125), rk4(field, x, 250)
    return fine, float(np.sqrt(((coarse-fine)**2).sum(1).mean()))
