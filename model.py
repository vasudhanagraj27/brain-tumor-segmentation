import torch
import torch.nn as nn


class ConvBlock3D_BN(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(out_ch),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate3D(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.w_gate = nn.Conv3d(gate_ch, inter_ch, kernel_size=1, bias=True)
        self.w_skip = nn.Conv3d(skip_ch, inter_ch, kernel_size=1, bias=True)
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        g = self.w_gate(gate)
        s = self.w_skip(skip)
        attn = self.psi(self.relu(g + s))
        return skip * attn


class AttentionUNet3D_BN(nn.Module):
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()
        self.enc1 = ConvBlock3D_BN(in_channels, 16)
        self.enc2 = ConvBlock3D_BN(16, 32)
        self.enc3 = ConvBlock3D_BN(32, 64)
        self.enc4 = ConvBlock3D_BN(64, 128)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock3D_BN(128, 256)

        self.up4  = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec4 = ConvBlock3D_BN(256, 128)
        self.up3  = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D_BN(128, 64)
        self.up2  = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D_BN(64, 32)
        self.up1  = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D_BN(32, 16)

        self.attn4 = AttentionGate3D(gate_ch=128, skip_ch=128, inter_ch=64)
        self.attn3 = AttentionGate3D(gate_ch=64,  skip_ch=64,  inter_ch=32)
        self.attn2 = AttentionGate3D(gate_ch=32,  skip_ch=32,  inter_ch=16)
        self.attn1 = AttentionGate3D(gate_ch=16,  skip_ch=16,  inter_ch=8)

        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        up4 = self.up4(b)
        d4  = self.dec4(torch.cat([up4, self.attn4(up4, e4)], dim=1))
        up3 = self.up3(d4)
        d3  = self.dec3(torch.cat([up3, self.attn3(up3, e3)], dim=1))
        up2 = self.up2(d3)
        d2  = self.dec2(torch.cat([up2, self.attn2(up2, e2)], dim=1))
        up1 = self.up1(d2)
        d1  = self.dec1(torch.cat([up1, self.attn1(up1, e1)], dim=1))

        return self.out_conv(d1)
