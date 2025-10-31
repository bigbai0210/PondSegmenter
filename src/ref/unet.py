import torch
import torch.nn as nn


class CBA(nn.Module):
    def __init__(self, inc, ouc):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(inc, ouc, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ouc),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layer(x)


class StackedConv(nn.Module):
    def __init__(self, inc, ouc, repeats):
        super().__init__()
        self.layer = nn.Sequential(
            CBA(inc, ouc),
            *[CBA(ouc, ouc) for _ in range(repeats)],
        )

    def forward(self, x):
        return self.layer(x)


class Down(nn.Module):
    def __init__(self, inc, ouc, repeats):
        super().__init__()
        self.layer = nn.Sequential(
            nn.MaxPool2d(2),
            StackedConv(inc, ouc, repeats),
        )

    def forward(self, x):
        return self.layer(x)


class Up(nn.Module):
    def __init__(self, inc, ouc, repeats):
        super().__init__()
        self.up = nn.ConvTranspose2d(inc, inc // 2, kernel_size=2, stride=2)
        self.cv = StackedConv(inc // 2 + ouc, ouc, repeats)

    def forward(self, x1, x2):
        return self.cv(torch.cat([x2, self.up(x1)], dim=1))


class UNet(nn.Module):
    BASE_CHANNELS = 64, 128, 256, 512, 1024  # 基础通道数配置

    def __init__(self, width_multiple=1.0, repeats=1):
        super(UNet, self).__init__()
        # 应用宽度乘数
        c0, c1, c2, c3, c4 = [int(ch * width_multiple) for ch in self.BASE_CHANNELS]
        # 编码器 (下采样路径)
        self.inc = StackedConv(3, c0, repeats)
        self.down1 = Down(c0, c1, repeats)
        self.down2 = Down(c1, c2, repeats)
        self.down3 = Down(c2, c3, repeats)
        self.down4 = Down(c3, c4, repeats)
        # 解码器 (上采样路径)
        self.up1 = Up(c4, c3, repeats)
        self.up2 = Up(c3, c2, repeats)
        self.up3 = Up(c2, c1, repeats)
        self.up4 = Up(c1, c0, repeats)
        self.outc = nn.Conv2d(c0, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


def export_to_onnx(model, input_shape, export_path="unet_model.onnx"):
    model.eval()
    torch.onnx.export(
        model,
        torch.randn(1, *input_shape),
        export_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=12,
        verbose=False,
    )


# 使用示例
if __name__ == "__main__":
    # 创建可配置的模型实例
    model = UNet(width_multiple=1, repeats=1)

    # 打印模型参数数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params}")

    # 导出模型
    export_to_onnx(model, (3, 256, 256), "unet_model.onnx")
