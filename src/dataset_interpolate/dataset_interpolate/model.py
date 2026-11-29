"""Frame-wise pose and trunk motion from a window of nine local IMUs."""

import torch
from torch import nn
from torch.nn import functional as F


def rotation_matrix(six):
    """Turn two columns into a proper rotation, including degenerate predictions."""
    first, second = six.split(3, dim=-1)
    first = torch.where(
        first.norm(dim=-1, keepdim=True) > 1e-6, F.normalize(first, dim=-1),
        first.new_tensor([1., 0., 0.]),
    )
    third = torch.linalg.cross(first, second, dim=-1)
    basis = F.one_hot(first.abs().argmin(dim=-1), num_classes=3).to(first.dtype)
    third = F.normalize(torch.where(
        third.norm(dim=-1, keepdim=True) > 1e-6, third,
        torch.linalg.cross(first, basis, dim=-1),
    ), dim=-1)
    return torch.stack((first, torch.linalg.cross(third, first, dim=-1), third), dim=-1)


class NineIMUModel(nn.Module):
    """A bidirectional LSTM with frame-wise pose and trunk heads."""

    def __init__(self, input_dim, segment_count, pelvis_index, *, embedding_size,
                 hidden_size, num_layers, dropout):
        super().__init__()
        self.segment_count = segment_count
        self.projection = nn.Sequential(nn.Linear(input_dim, embedding_size), nn.ReLU(), nn.Dropout(dropout))
        self.encoder = nn.LSTM(embedding_size, hidden_size, num_layers=num_layers,
                               dropout=dropout if num_layers > 1 else 0.,
                               batch_first=True, bidirectional=True)
        self.position_size = 3 * (segment_count - 1)
        self.pose_head = nn.Linear(2 * hidden_size, self.position_size + 6 * segment_count)
        self.trunk_head = nn.Linear(2 * hidden_size, 4)
        self.register_buffer('nonroot', torch.tensor([i for i in range(segment_count) if i != pelvis_index]))
        with torch.no_grad():
            identity = self.pose_head.bias.new_tensor([1., 0., 0., 0., 1., 0.])
            self.pose_head.bias[self.position_size:].copy_(identity.repeat(segment_count))

    def forward(self, x):
        features, _ = self.encoder(self.projection(x))
        values = self.pose_head(features)
        b, t = x.shape[:2]
        position = x.new_zeros((b, t, self.segment_count, 3)).index_copy(
            2, self.nonroot, values[..., :self.position_size].reshape(b, t, -1, 3))
        rotation = rotation_matrix(values[..., self.position_size:].reshape(b, t, self.segment_count, 6))
        return {'pose': position, 'rotation': rotation, 'trunk': self.trunk_head(features)}
