"""CPU-testable V5 sampling constants; no Isaac imports or geometry mutations."""
import torch

BASE_STARTS = ((0., 0.), (.035, 0.), (.005, .04), (.005, -.04),
               (.03, .03), (.03, -.03), (.055, 0.), (.055, .04))
FAR_STARTS = ((.062, .062), (.062, -.062), (.062, 0.))
EXTENDED_STARTS = BASE_STARTS + FAR_STARTS
# 3/13 exact centre; other entries spread over original and extended starts.
TRAIN_STARTS = ((0., 0.),) * 3 + BASE_STARTS[1:] + FAR_STARTS

def assign_j5(response, ids, old, new, blend, scale, dt):
    """Coherent per-episode interpolation; never modifies J4 parameters."""
    mix = lambda key: old[key] + blend * (new[key] - old[key])
    response.width_pos[ids, 1] = torch.deg2rad(mix('positive_width_deg') * scale)
    response.width_neg[ids, 1] = torch.deg2rad(mix('negative_width_deg') * scale)
    response.tau[ids, 1] = mix('tau_s') * scale
    response.delay_steps[ids, 1] = torch.ceil(mix('delay_s') * scale / dt).long()
    if torch.any(response.delay_steps[ids] >= response.capacity):
        raise ValueError('V5 response delay exceeds buffer')

def initialize_zero_consistent_history(response, ids, uniform):
    """Pre-held commands inside the play interval give physical zero output.

    This randomizes hidden command history without moving the accepted pose or
    treating goal-reference offsets as a new physical joint reference.
    """
    held = .95 * (-response.width_neg[ids] + uniform *
                 (response.width_pos[ids] + response.width_neg[ids]))
    response.reset(ids)
    response.history[:, ids] = held
    response.delayed[ids] = held
    return held
