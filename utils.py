"""
Utility functions for SeRMS
"""

import numpy as np
import math


class DotDict(dict):
    """Dictionary with dot notation access."""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def evaluate_location(y, top_k_pred, K=20):
    """
    Calculate Hit Ratio and MRR metrics.

    Args:
        y: Ground truth labels (batch,)
        top_k_pred: Top-K predictions (batch, K)
        K: Number of top predictions to consider

    Returns:
        hit_ratio: Hit ratio at each K
        mrr: Mean Reciprocal Rank
    """
    total_num = top_k_pred.shape[0]
    hit_ratio = np.zeros(K)
    mrr = []

    for i in range(total_num):
        rank = np.where(top_k_pred[i] == y[i])[0]
        if len(rank) > 0:
            mrr.append(1.0 / (rank[0] + 1))
        else:
            mrr.append(0.0)

        for j in range(1, K+1):
            if y[i] in set(top_k_pred[i, :j]):
                hit_ratio[j-1] = hit_ratio[j-1] + 1

    hit_ratio = hit_ratio / total_num
    mrr = np.mean(mrr)
    return hit_ratio, mrr


def rad(d):
    """Convert degrees to radians."""
    return d * math.pi / 180.0


def haversine_distance(lat1, lng1, lat2, lng2):
    """
    Calculate distance between two coordinates using Haversine formula.

    Args:
        lat1, lng1: First coordinate
        lat2, lng2: Second coordinate

    Returns:
        Distance in kilometers
    """
    EARTH_RADIUS = 6378.137
    rad_lat1 = rad(lat1)
    rad_lat2 = rad(lat2)
    a = rad_lat1 - rad_lat2
    b = rad(lng1) - rad(lng2)
    s = 2 * math.asin(math.sqrt(
        math.pow(math.sin(a/2), 2) +
        math.cos(rad_lat1) * math.cos(rad_lat2) * math.pow(math.sin(b/2), 2)
    ))
    s = s * EARTH_RADIUS
    return s


def softmax(x):
    """Numerically stable softmax."""
    x = x - np.max(x, axis=1, keepdims=True)
    x = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)
    return x
