"""Graph neural network counterpart to CNN/event_maritime/model.py's
CenterNetLite -- same task (event-frame ship detection), same input/output
convention, different backbone, so the two are directly comparable as part of
the SNN / CNN / GNN / Transformer study mentioned in the top-level README.

Follows the Vision GNN idea (Han et al., "Vision GNN: An Image is Worth Graph
of Nodes", NeurIPS 2022): treat each spatial location of a feature map as a
graph node and replace convolution's fixed kernel with message passing over a
*dynamic* graph, where a node's edges go to whichever other nodes are most
similar in feature space rather than to a fixed spatial pattern. Concretely,
each node's incoming edges connect it to the k feature-nearest neighbors
among the candidates in a local window around it (found via `F.unfold` and a
top-k on feature-space distance -- fully vectorized, no external graph
library or explicit adjacency list needed).

Running graph message passing at full stride-4 resolution is not memory
tractable (a single sequence frame can have 40k+ nodes, and every node
materializes a whole window of candidate-neighbor features), so this model
downsamples further to stride 16 for the graph-reasoning stage -- the same
trick Vision GNN itself uses (14x14 patches on ImageNet, not raw pixels) --
then upsamples back and fuses with a stride-4 skip connection before the
detection heads, so small-ship spatial precision at stride 4 is preserved.
`--width`/`--depth` scale the model up for GPU training, same as the CNN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_act(in_ch, out_ch, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Grapher(nn.Module):
    """Local dynamic graph convolution over a (B,C,H,W) feature map. Every
    pixel is a node; for each node, candidate neighbors are the `window` x
    `window` pixels around it (via F.unfold), and the actual edges are the
    `k` candidates closest to it in feature space (an EdgeConv-style
    max-aggregated message: max_j MLP([x_i, x_j - x_i]))."""

    def __init__(self, ch, k=9, window=7):
        super().__init__()
        assert k < window * window, "k must be smaller than the candidate window"
        self.k = k
        self.window = window
        self.pad = window // 2
        self.edge_mlp = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        ww = self.window * self.window

        cand = F.unfold(x, kernel_size=self.window, padding=self.pad)  # (B, C*ww, N)
        cand = cand.view(b, c, ww, n).permute(0, 3, 2, 1)  # (B, N, ww, C)
        center = x.view(b, c, n).permute(0, 2, 1).unsqueeze(2)  # (B, N, 1, C)

        # Dynamic edges: the k candidates closest in feature space, not the
        # k nearest in space -- this is what makes it graph message passing
        # rather than an ordinary local convolution.
        dist = ((cand - center) ** 2).sum(-1)  # (B, N, ww)
        idx = dist.topk(self.k, dim=-1, largest=False).indices  # (B, N, k)
        neighbors = torch.gather(cand, 2, idx.unsqueeze(-1).expand(-1, -1, -1, c))  # (B, N, k, C)

        center_exp = center.expand(-1, -1, self.k, -1)
        edge_in = torch.cat([center_exp, neighbors - center_exp], dim=-1)  # (B, N, k, 2C)
        edge_in = edge_in.permute(0, 3, 1, 2)  # (B, 2C, N, k)
        edge_out = self.edge_mlp(edge_in)  # (B, C, N, k)
        node_feat, _ = edge_out.max(dim=-1)  # (B, C, N) -- max aggregation over neighbors

        node_feat = node_feat.view(b, c, h, w)
        out = self.out_proj(node_feat)
        return self.act(out + x)


class FFN(nn.Module):
    """Per-node feed-forward (1x1 convs), the Grapher's usual companion in a
    ViG block -- lets each node mix its own aggregated features channel-wise
    between rounds of message passing."""

    def __init__(self, ch, hidden_mult=2):
        super().__init__()
        hidden = ch * hidden_mult
        self.net = nn.Sequential(
            nn.Conv2d(ch, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, ch, 1),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return x + self.net(x)


class GNNBlock(nn.Module):
    def __init__(self, ch, k=9, window=7):
        super().__init__()
        self.grapher = Grapher(ch, k=k, window=window)
        self.ffn = FFN(ch)

    def forward(self, x):
        return self.ffn(self.grapher(x))


class EventGNN(nn.Module):
    def __init__(self, in_ch=2, width=64, depth=6, k=9, window=7, extra_down=2):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn_act(in_ch, width // 2, stride=2),
            conv_bn_act(width // 2, width, stride=2),
        )  # -> stride 4, matches CenterNetLite's output stride

        # Downsample further before graph reasoning: at stride 4 a sequence
        # frame has 10k-40k+ nodes, and every Grapher call materializes a
        # (B, N, window^2, C) candidate tensor -- untenable at that node
        # count. Stride 4*2^extra_down keeps the graph small enough to be
        # GPU-memory-friendly while still learning long-range structure.
        self.downsample = nn.Sequential(*[conv_bn_act(width, width, stride=2) for _ in range(extra_down)])
        self.body = nn.Sequential(*[GNNBlock(width, k=k, window=window) for _ in range(depth)])
        self.upsample = nn.Sequential(*[
            nn.Sequential(
                nn.ConvTranspose2d(width, width, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
            for _ in range(extra_down)
        ])
        self.fuse = conv_bn_act(width * 2, width)  # skip (stride 4) + graph features, back to stride 4

        self.heatmap_head = nn.Sequential(
            conv_bn_act(width, width),
            nn.Conv2d(width, 1, 1),
        )
        self.wh_head = nn.Sequential(
            conv_bn_act(width, width),
            nn.Conv2d(width, 2, 1),
        )
        self.offset_head = nn.Sequential(
            conv_bn_act(width, width),
            nn.Conv2d(width, 2, 1),
        )

        # Same CenterNet trick as the CNN: start the heatmap head predicting
        # "background everywhere" (sigmoid ~0.01) so focal loss is
        # well-behaved from epoch 0.
        nn.init.constant_(self.heatmap_head[-1].bias, -4.595)

    def forward(self, x):
        feat4 = self.stem(x)
        feat_g = self.body(self.downsample(feat4))
        feat_g = self.upsample(feat_g)
        if feat_g.shape[-2:] != feat4.shape[-2:]:
            feat_g = F.interpolate(feat_g, size=feat4.shape[-2:], mode="nearest")
        feat = self.fuse(torch.cat([feat4, feat_g], dim=1))

        heatmap = torch.sigmoid(self.heatmap_head(feat))
        wh = torch.relu(self.wh_head(feat))  # box sizes are non-negative
        offset = self.offset_head(feat)
        return heatmap, wh, offset
