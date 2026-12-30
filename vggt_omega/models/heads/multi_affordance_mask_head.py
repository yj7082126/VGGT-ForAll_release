"""Fixed-class spatial affordance-mask head for VGGT features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dense_head import _make_dense_resize_layer, _make_fusion_block, _make_scratch
from .utils import create_uv_grid, position_grid_to_embed


class MultiAffordanceMaskHeadV2(nn.Module):
    """DPT-style fixed-class mask decoder with a separate register-query path."""

    def __init__(
        self,
        dim_in=2048,
        hidden_dim=256,
        num_affordances=9,
        num_heads=4,
        register_layers=1,
        intermediate_layer_idx=(4, 11, 17, 23),
        patch_size=16,
        use_registers=True,
    ):
        super().__init__()
        if len(intermediate_layer_idx) != 4:
            raise ValueError("MultiAffordanceMaskHeadV2 expects four aggregator layers")
        if patch_size % 4 != 0:
            raise ValueError("patch_size must be divisible by 4")

        self.num_affordances = num_affordances
        self.intermediate_layer_idx = intermediate_layer_idx
        self.patch_size = patch_size
        self.use_registers = use_registers
        self.final_shuffle_factor = patch_size // 4

        out_channels = [hidden_dim, 2 * hidden_dim, 4 * hidden_dim, 4 * hidden_dim]
        self.patch_norms = nn.ModuleList([
            nn.LayerNorm(dim_in, eps=1e-5) for _ in intermediate_layer_idx
        ])
        self.patch_projections = nn.ModuleList([
            nn.Conv2d(dim_in, channels, 1) for channels in out_channels
        ])
        self.patch_resize_layers = nn.ModuleList([
            _make_dense_resize_layer(out_channels[0], 4.0),
            _make_dense_resize_layer(out_channels[1], 2.0),
            _make_dense_resize_layer(out_channels[2], 1.0),
            _make_dense_resize_layer(out_channels[3], 0.5),
        ])
        self.patch_layer_weights = nn.Parameter(torch.zeros(4))

        self.scratch = _make_scratch(out_channels, hidden_dim)
        self.refinenet1 = _make_fusion_block(hidden_dim)
        self.refinenet2 = _make_fusion_block(hidden_dim)
        self.refinenet3 = _make_fusion_block(hidden_dim)
        self.refinenet4 = _make_fusion_block(hidden_dim, has_residual=False)
        self.mask_features = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )

        self.affordance_queries = nn.Parameter(
            torch.empty(1, num_affordances, hidden_dim)
        )
        if use_registers:
            self.register_projections = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden_dim))
                for _ in intermediate_layer_idx
            ])
            self.register_layer_weights = nn.Parameter(torch.zeros(4))
            self.scene_register_decoder = nn.ModuleList([
                self._make_decoder_layer(hidden_dim, num_heads)
                for _ in range(register_layers)
            ])
            self.frame_register_decoder = self._make_decoder_layer(
                hidden_dim, num_heads
            )
        else:
            self.register_projections = None
            self.register_layer_weights = None
            self.scene_register_decoder = None
            self.frame_register_decoder = None

        self.query_norm = nn.LayerNorm(hidden_dim)
        self.query_projection = nn.Linear(hidden_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(hidden_dim ** -0.5)))
        self.mask_upsampler = nn.Sequential(
            nn.Conv2d(
                num_affordances, num_affordances,
                kernel_size=3, padding=1, groups=num_affordances,
            ),
            nn.GELU(),
            nn.Conv2d(
                num_affordances,
                num_affordances * self.final_shuffle_factor**2,
                kernel_size=1,
                groups=num_affordances,
            ),
        )
        self.reset_parameters()

    @staticmethod
    def _make_decoder_layer(hidden_dim, num_heads):
        return nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.xavier_uniform_(module.out_proj.weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
                    nn.init.zeros_(module.out_proj.bias)
        nn.init.trunc_normal_(self.affordance_queries, std=0.02)
        nn.init.zeros_(self.patch_layer_weights)
        if self.register_layer_weights is not None:
            nn.init.zeros_(self.register_layer_weights)

    @torch.no_grad()
    def initialize_from_dense_head(self, dense_head):
        for norm in self.patch_norms:
            norm.load_state_dict(dense_head.norm.state_dict())
        for target, source in zip(self.patch_projections, dense_head.projects):
            target.load_state_dict(source.state_dict())
        for target, source in zip(
            self.patch_resize_layers, dense_head.resize_layers
        ):
            target.load_state_dict(source.state_dict())
        for name in ("layer1_rn", "layer2_rn", "layer3_rn", "layer4_rn"):
            getattr(self.scratch, name).load_state_dict(
                getattr(dense_head.scratch, name).state_dict()
            )
        for name in ("refinenet1", "refinenet2", "refinenet3", "refinenet4"):
            getattr(self, name).load_state_dict(
                getattr(dense_head.scratch, name).state_dict()
            )

    def _add_position_embedding(self, feature, image_size, ratio=0.1):
        height, width = image_size
        grid = create_uv_grid(
            feature.shape[-1], feature.shape[-2],
            aspect_ratio=width / height,
            dtype=feature.dtype,
            device=feature.device,
        )
        grid = position_grid_to_embed(grid, feature.shape[1])
        return feature + ratio * grid.permute(2, 0, 1)[None]

    def _decode_patches(
        self, aggregated_tokens_list, patch_token_start, image_size
    ):
        first_tokens = aggregated_tokens_list[self.intermediate_layer_idx[0]]
        batch_size, num_frames = first_tokens.shape[:2]
        num_patches = first_tokens.shape[2] - patch_token_start
        grid_h = image_size[0] // self.patch_size
        grid_w = image_size[1] // self.patch_size
        if grid_h * grid_w != num_patches:
            raise ValueError(
                f"Cannot reshape {num_patches} patch tokens into {grid_h}x{grid_w}"
            )

        patch_weights = self.patch_layer_weights.softmax(0) * 4
        features = []
        for index, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = aggregated_tokens_list[layer_idx].float()
            patches = self.patch_norms[index](tokens[:, :, patch_token_start:])
            patches = patches.reshape(
                batch_size * num_frames, grid_h, grid_w, patches.shape[-1]
            ).permute(0, 3, 1, 2)
            patches = self.patch_projections[index](patches)
            patches = self._add_position_embedding(patches, image_size)
            patches = self.patch_resize_layers[index](patches)
            features.append(patch_weights[index] * patches)

        layer1, layer2, layer3, layer4 = [
            projection(feature)
            for projection, feature in zip(
                (
                    self.scratch.layer1_rn,
                    self.scratch.layer2_rn,
                    self.scratch.layer3_rn,
                    self.scratch.layer4_rn,
                ),
                features,
            )
        ]
        fused = self.refinenet4(layer4, size=layer3.shape[-2:])
        fused = self.refinenet3(fused, layer3, size=layer2.shape[-2:])
        fused = self.refinenet2(fused, layer2, size=layer1.shape[-2:])
        fused = self.refinenet1(fused, layer1, size=layer1.shape[-2:])
        fused = self._add_position_embedding(fused, image_size)
        return self.mask_features(fused), batch_size, num_frames

    def _decode_queries(
        self, aggregated_tokens_list, patch_token_start, batch_size, num_frames
    ):
        queries = self.affordance_queries.expand(batch_size, -1, -1)
        if not self.use_registers:
            return queries[:, None].expand(-1, num_frames, -1, -1)

        register_weights = self.register_layer_weights.softmax(0)
        registers = 0
        for index, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = aggregated_tokens_list[layer_idx].float()
            layer_registers = self.register_projections[index](
                tokens[:, :, 1:patch_token_start]
            )
            registers = registers + register_weights[index] * layer_registers

        scene_memory = registers.flatten(1, 2)
        for decoder in self.scene_register_decoder:
            queries = decoder(queries, scene_memory)

        num_registers, hidden_dim = registers.shape[2:]
        frame_memory = registers.reshape(
            batch_size * num_frames, num_registers, hidden_dim
        )
        frame_queries = queries[:, None].expand(
            -1, num_frames, -1, -1
        ).reshape(batch_size * num_frames, self.num_affordances, hidden_dim)
        frame_queries = self.frame_register_decoder(frame_queries, frame_memory)
        return frame_queries.reshape(
            batch_size, num_frames, self.num_affordances, hidden_dim
        )

    def forward(self, aggregated_tokens_list, patch_token_start, image_size):
        spatial_features, batch_size, num_frames = self._decode_patches(
            aggregated_tokens_list, patch_token_start, image_size
        )
        frame_queries = self._decode_queries(
            aggregated_tokens_list, patch_token_start, batch_size, num_frames
        )
        frame_queries = self.query_projection(self.query_norm(frame_queries))

        spatial_h, spatial_w = spatial_features.shape[-2:]
        spatial_features = spatial_features.reshape(
            batch_size, num_frames, -1, spatial_h, spatial_w
        )
        scale = self.logit_scale.exp().clamp(max=1.0)
        low_res_logits = torch.einsum(
            "bskd,bsdxy->bksxy", frame_queries, spatial_features
        ) * scale

        logits = low_res_logits.permute(0, 2, 1, 3, 4).reshape(
            batch_size * num_frames,
            self.num_affordances,
            spatial_h,
            spatial_w,
        )
        logits = F.pixel_shuffle(
            self.mask_upsampler(logits), self.final_shuffle_factor
        )
        if logits.shape[-2:] != tuple(image_size):
            logits = F.interpolate(
                logits, size=image_size, mode="bilinear", align_corners=False
            )
        mask_logits = logits.reshape(
            batch_size, num_frames, self.num_affordances, *image_size
        ).permute(0, 2, 1, 3, 4).contiguous()

        return {
            "mask_logits": mask_logits,
            "low_res_mask_logits": low_res_logits,
        }


class _ResidualRefinement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.GELU()

    def forward(self, feature):
        return feature + self.conv2(self.activation(self.conv1(feature)))


class _ChannelReducingUpsample(nn.Module):
    """Double spatial resolution while reducing channels before refinement."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, out_channels, 1)
        self.refine = _ResidualRefinement(out_channels)

    def forward(self, feature):
        feature = F.interpolate(feature, scale_factor=2, mode="bilinear", align_corners=False)
        return self.refine(self.projection(feature))


class MultiAffordanceMaskHeadV3Native512(MultiAffordanceMaskHeadV2):
    """Direct native-resolution decoder for frozen VGGT-Omega-1B-512 features."""

    native_resolution_decoder = True
    requires_source_images = True

    def __init__(
        self,
        dim_in=2048,
        hidden_dim=256,
        num_affordances=9,
        num_heads=4,
        register_layers=1,
        intermediate_layer_idx=(4, 11, 17, 23),
        patch_size=16,
        use_registers=True,
    ):
        super().__init__(
            dim_in=dim_in,
            hidden_dim=hidden_dim,
            num_affordances=num_affordances,
            num_heads=num_heads,
            register_layers=register_layers,
            intermediate_layer_idx=intermediate_layer_idx,
            patch_size=patch_size,
            use_registers=use_registers,
        )
        semantic_dim = max(hidden_dim // 2, 128)
        half_dim = max(semantic_dim // 2, 64)
        full_dim = max(half_dim // 2, 32)
        rgb_dim = 16
        self.mask_upsampler = None
        self.native_semantic_refine = _ResidualRefinement(hidden_dim)
        self.native_projection = nn.Conv2d(hidden_dim, semantic_dim, 1)
        self.native_upsample_half = _ChannelReducingUpsample(semantic_dim, half_dim)
        self.native_upsample_full = _ChannelReducingUpsample(half_dim, full_dim)
        self.native_rgb_stem = nn.Sequential(
            nn.Conv2d(3, rgb_dim, 3, padding=1), nn.GELU(),
            _ResidualRefinement(rgb_dim),
        )
        self.native_fuse = nn.Sequential(
            nn.Conv2d(full_dim + rgb_dim, full_dim, 3, padding=1), nn.GELU(),
            _ResidualRefinement(full_dim),
        )
        self.query_projection = nn.Linear(hidden_dim, full_dim)
        self.low_res_query_projection = nn.Linear(hidden_dim, semantic_dim)
        self.reset_parameters()

    def _decode_patches_native(self, aggregated_tokens_list, patch_token_start, image_size):
        first_tokens = aggregated_tokens_list[self.intermediate_layer_idx[0]]
        batch_size, num_frames = first_tokens.shape[:2]
        num_patches = first_tokens.shape[2] - patch_token_start
        grid_h, grid_w = image_size[0] // self.patch_size, image_size[1] // self.patch_size
        if grid_h * grid_w != num_patches:
            raise ValueError(f"Cannot reshape {num_patches} patch tokens into {grid_h}x{grid_w}")

        patch_weights = self.patch_layer_weights.softmax(0) * 4
        features = []
        for index, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = aggregated_tokens_list[layer_idx]
            patches = self.patch_norms[index](tokens[:, :, patch_token_start:])
            patches = patches.reshape(batch_size * num_frames, grid_h, grid_w, patches.shape[-1]).permute(0, 3, 1, 2)
            patches = self.patch_projections[index](patches)
            patches = self._add_position_embedding(patches, image_size)
            features.append(patch_weights[index] * self.patch_resize_layers[index](patches))

        layer1, layer2, layer3, layer4 = [
            projection(feature) for projection, feature in zip(
                (self.scratch.layer1_rn, self.scratch.layer2_rn, self.scratch.layer3_rn, self.scratch.layer4_rn),
                features,
            )
        ]
        fused = self.refinenet4(layer4, size=layer3.shape[-2:])
        fused = self.refinenet3(fused, layer3, size=layer2.shape[-2:])
        fused = self.refinenet2(fused, layer2, size=layer1.shape[-2:])
        fused = self.refinenet1(fused, layer1, size=layer1.shape[-2:])
        fused = self._add_position_embedding(fused, image_size)
        return self.mask_features(fused), batch_size, num_frames

    def _decode_queries_native(self, aggregated_tokens_list, patch_token_start, batch_size, num_frames):
        queries = self.affordance_queries.expand(batch_size, -1, -1)
        if not self.use_registers:
            return queries[:, None].expand(-1, num_frames, -1, -1)

        register_weights = self.register_layer_weights.softmax(0)
        registers = 0
        for index, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = aggregated_tokens_list[layer_idx]
            registers = registers + register_weights[index] * self.register_projections[index](tokens[:, :, 1:patch_token_start])
        scene_memory = registers.flatten(1, 2)
        for decoder in self.scene_register_decoder:
            queries = decoder(queries, scene_memory)
        num_registers, hidden_dim = registers.shape[2:]
        frame_memory = registers.reshape(batch_size * num_frames, num_registers, hidden_dim)
        frame_queries = queries[:, None].expand(-1, num_frames, -1, -1).reshape(
            batch_size * num_frames, self.num_affordances, hidden_dim
        )
        frame_queries = self.frame_register_decoder(frame_queries, frame_memory)
        return frame_queries.reshape(batch_size, num_frames, self.num_affordances, hidden_dim)

    def forward(self, aggregated_tokens_list, patch_token_start, image_size, source_images=None):
        if source_images is None:
            raise ValueError("v3_native512 requires source_images for native RGB detail fusion")
        if tuple(source_images.shape[-2:]) != tuple(image_size):
            raise ValueError(f"source image shape {tuple(source_images.shape[-2:])} != decoder size {tuple(image_size)}")

        spatial, batch_size, num_frames = self._decode_patches_native(
            aggregated_tokens_list, patch_token_start, image_size
        )
        queries = self.query_norm(self._decode_queries_native(
            aggregated_tokens_list, patch_token_start, batch_size, num_frames
        ))
        spatial = self.native_projection(self.native_semantic_refine(spatial))
        spatial_h, spatial_w = spatial.shape[-2:]
        low_queries = self.low_res_query_projection(queries)
        low_res_logits = torch.einsum(
            "bskd,bsdxy->bksxy",
            low_queries,
            spatial.reshape(batch_size, num_frames, spatial.shape[1], spatial_h, spatial_w),
        ) * self.logit_scale.exp().clamp(max=1.0)

        spatial = self.native_upsample_half(spatial)
        spatial = self.native_upsample_full(spatial)
        if spatial.shape[-2:] != tuple(image_size):
            spatial = F.interpolate(spatial, size=image_size, mode="bilinear", align_corners=False)
        rgb = self.native_rgb_stem(source_images.reshape(batch_size * num_frames, 3, *image_size))
        spatial = self.native_fuse(torch.cat((spatial, rgb), dim=1))
        spatial = self._add_position_embedding(spatial, image_size)
        full_queries = self.query_projection(queries)
        mask_logits = torch.einsum(
            "bskd,bsdxy->bksxy",
            full_queries,
            spatial.reshape(batch_size, num_frames, spatial.shape[1], *image_size),
        ) * self.logit_scale.exp().clamp(max=1.0)
        return {"mask_logits": mask_logits, "low_res_mask_logits": low_res_logits}


@torch.no_grad()
def initialize_multi_affordance_mask_head(head, dense_head=None):
    head.reset_parameters()
    if dense_head is not None:
        head.initialize_from_dense_head(dense_head)
    return head
