# custom 2.5d-cnn feature extractor for stable-baselines3's MultiInputPolicy (used for dict observations).
# folds the local 3d cave grid (5 height layers x 6 binary channels = 30 2d channels) into standard conv2d
# layers (much faster than conv3d while letting each filter see all 5 heights at once), then combines those
# spatial features with 6 local agent stats (no global map or diamond coords).

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class Voxel25DExtractor(BaseFeaturesExtractor):
    """ Turn dict cave observations (local voxel grid and 6 agent stats) into one feature vector. """

    def __init__(self, observation_space, features_dim=256):
        # sb3 calls this module first on every obs dict, then passes the flat features_dim output to actor and critic
        super().__init__(observation_space, features_dim)

        # obs["voxels"] has shape (30, 7, 7) or (30, 5, 5): 5 height slices (dy -2 to +2) x 6 binary maps
        # (air, stone, lava, diamond, bedrock, visited); obs["scalars"] has shape (6,)
        voxel_shape = observation_space["voxels"].shape
        scalars_dim = int(observation_space["scalars"].shape[0])
        in_channels, grid_h, grid_w = int(voxel_shape[0]), int(voxel_shape[1]), int(voxel_shape[2])

        # three 3x3 stride-1 convs give a 7x7 receptive field while keeping spatial size intact on the first two layers
        # on 5x5 or 7x7 grids, final_pad=0 trims the border by 1 per side (7x7 to 5x5, or 5x5 to 3x3) to shrink the flatten size
        # final_pad=1 is a safety fallback so grids smaller than 3x3 never collapse below 1x1
        final_pad = 0 if (grid_h >= 3 and grid_w >= 3) else 1
        self.cnn = nn.Sequential(
            # (batch, 30, H, W) to (batch, 64, H, W)
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # (batch, 64, H, W) to (batch, 64, H, W)
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # (batch, 64, 7, 7) to (batch, 64, 5, 5), or (batch, 64, 5, 5) to (batch, 64, 3, 3)
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=final_pad),
            nn.ReLU(),
            # flatten spatial map to (batch, 1600) for 7x7 or (batch, 576) for 5x5
            nn.Flatten(),
        )

        # pass one fake zero batch without tracking gradients so conv_flat_dim adapts automatically to 5x5 or 7x7 grids
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, grid_h, grid_w, dtype=torch.float32)
            conv_flat_dim = int(self.cnn(dummy).shape[1])

        # compress flattened conv output from (batch, conv_flat_dim) to (batch, 192)
        self.spatial_fc = nn.Sequential(
            nn.Linear(conv_flat_dim, 192),
            nn.ReLU(),
        )

        # small mlp for the 6 local agent stats: sin/cos yaw, normalized height, clear headroom above,
        # standing on solid ground, and episode step fraction (no global x/z or diamond coordinates)
        # maps (batch, 6) to (batch, 32)
        self.scalar_net = nn.Sequential(
            nn.Linear(scalars_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        # combine 192 spatial features + 32 agent stat features into the shared output (batch, 224) to (batch, features_dim)
        self.fusion = nn.Sequential(
            nn.Linear(192 + 32, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        """ Run the 2.5D-CNN and scalar MLP branches and fuse them into one feature vector. """
        # make sure both dict inputs are float32 tensors before entering pytorch layers
        voxels = observations["voxels"].float()
        scalars = observations["scalars"].float()

        # extract spatial features (batch, 192) and local stat features (batch, 32)
        spatial_feat = self.spatial_fc(self.cnn(voxels))
        scalar_feat = self.scalar_net(scalars)

        # concatenate along the feature axis to (batch, 224) and project to (batch, features_dim)
        return self.fusion(torch.cat([spatial_feat, scalar_feat], dim=1))
