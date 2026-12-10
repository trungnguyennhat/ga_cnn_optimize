# pnnx model stat
# model inputshape = [1,3,64,64]f32
# FLOPS = 5.662G
# memory OPS = 16.242M

import os
import numpy as np
import tempfile, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision
    import torchaudio
except:
    pass

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.convbn2d_0 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=3, kernel_size=(3,3), out_channels=64, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.stem_2 = nn.ReLU()
        self.convbn2d_1 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_0_0_residual_2 = nn.ReLU()
        self.convbn2d_2 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_0_0_relu = nn.ReLU()
        self.convbn2d_3 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_0_1_residual_2 = nn.ReLU()
        self.convbn2d_4 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_0_1_relu = nn.ReLU()
        self.convbn2d_5 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(2,2))
        self.stages_1_0_residual_2 = nn.ReLU()
        self.convbn2d_6 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(5,5), out_channels=64, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.convbn2d_7 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(1,1), out_channels=64, padding=(0,0), padding_mode='zeros', stride=(2,2))
        self.stages_1_0_relu = nn.ReLU()
        self.convbn2d_8 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(2,2))
        self.stages_2_0_residual_2 = nn.ReLU()
        self.convbn2d_9 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.convbn2d_10 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=64, kernel_size=(1,1), out_channels=256, padding=(0,0), padding_mode='zeros', stride=(2,2))
        self.stages_2_0_relu = nn.ReLU()
        self.convbn2d_11 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.stages_2_1_residual_2 = nn.ReLU()
        self.convbn2d_12 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.stages_2_1_relu = nn.ReLU()
        self.convbn2d_13 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.stages_2_2_residual_2 = nn.ReLU()
        self.convbn2d_14 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(3,3), out_channels=256, padding=(1,1), padding_mode='zeros', stride=(1,1))
        self.stages_2_2_relu = nn.ReLU()
        self.convbn2d_15 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(5,5), out_channels=128, padding=(2,2), padding_mode='zeros', stride=(2,2))
        self.stages_3_0_residual_2 = nn.ReLU()
        self.convbn2d_16 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=128, kernel_size=(5,5), out_channels=128, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.convbn2d_17 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=256, kernel_size=(1,1), out_channels=128, padding=(0,0), padding_mode='zeros', stride=(2,2))
        self.stages_3_0_relu = nn.ReLU()
        self.convbn2d_18 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=128, kernel_size=(5,5), out_channels=128, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_3_1_residual_2 = nn.ReLU()
        self.convbn2d_19 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=128, kernel_size=(5,5), out_channels=128, padding=(2,2), padding_mode='zeros', stride=(1,1))
        self.stages_3_1_relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(output_size=(1,1))
        self.classifier = nn.Linear(bias=True, in_features=128, out_features=7)

        archive = zipfile.ZipFile('model.pnnx.bin', 'r')
        self.convbn2d_0.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_0.bias', (64), 'float32')
        self.convbn2d_0.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_0.weight', (64,3,3,3), 'float32')
        self.convbn2d_1.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_1.bias', (64), 'float32')
        self.convbn2d_1.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_1.weight', (64,64,5,5), 'float32')
        self.convbn2d_2.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_2.bias', (64), 'float32')
        self.convbn2d_2.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_2.weight', (64,64,5,5), 'float32')
        self.convbn2d_3.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_3.bias', (64), 'float32')
        self.convbn2d_3.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_3.weight', (64,64,5,5), 'float32')
        self.convbn2d_4.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_4.bias', (64), 'float32')
        self.convbn2d_4.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_4.weight', (64,64,5,5), 'float32')
        self.convbn2d_5.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_5.bias', (64), 'float32')
        self.convbn2d_5.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_5.weight', (64,64,5,5), 'float32')
        self.convbn2d_6.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_6.bias', (64), 'float32')
        self.convbn2d_6.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_6.weight', (64,64,5,5), 'float32')
        self.convbn2d_7.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_7.bias', (64), 'float32')
        self.convbn2d_7.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_7.weight', (64,64,1,1), 'float32')
        self.convbn2d_8.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_8.bias', (256), 'float32')
        self.convbn2d_8.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_8.weight', (256,64,3,3), 'float32')
        self.convbn2d_9.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_9.bias', (256), 'float32')
        self.convbn2d_9.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_9.weight', (256,256,3,3), 'float32')
        self.convbn2d_10.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_10.bias', (256), 'float32')
        self.convbn2d_10.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_10.weight', (256,64,1,1), 'float32')
        self.convbn2d_11.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_11.bias', (256), 'float32')
        self.convbn2d_11.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_11.weight', (256,256,3,3), 'float32')
        self.convbn2d_12.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_12.bias', (256), 'float32')
        self.convbn2d_12.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_12.weight', (256,256,3,3), 'float32')
        self.convbn2d_13.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_13.bias', (256), 'float32')
        self.convbn2d_13.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_13.weight', (256,256,3,3), 'float32')
        self.convbn2d_14.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_14.bias', (256), 'float32')
        self.convbn2d_14.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_14.weight', (256,256,3,3), 'float32')
        self.convbn2d_15.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_15.bias', (128), 'float32')
        self.convbn2d_15.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_15.weight', (128,256,5,5), 'float32')
        self.convbn2d_16.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_16.bias', (128), 'float32')
        self.convbn2d_16.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_16.weight', (128,128,5,5), 'float32')
        self.convbn2d_17.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_17.bias', (128), 'float32')
        self.convbn2d_17.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_17.weight', (128,256,1,1), 'float32')
        self.convbn2d_18.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_18.bias', (128), 'float32')
        self.convbn2d_18.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_18.weight', (128,128,5,5), 'float32')
        self.convbn2d_19.bias = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_19.bias', (128), 'float32')
        self.convbn2d_19.weight = self.load_pnnx_bin_as_parameter(archive, 'convbn2d_19.weight', (128,128,5,5), 'float32')
        self.classifier.bias = self.load_pnnx_bin_as_parameter(archive, 'classifier.bias', (7), 'float32')
        self.classifier.weight = self.load_pnnx_bin_as_parameter(archive, 'classifier.weight', (7,128), 'float32')
        archive.close()

    def load_pnnx_bin_as_parameter(self, archive, key, shape, dtype, requires_grad=True):
        return nn.Parameter(self.load_pnnx_bin_as_tensor(archive, key, shape, dtype), requires_grad)

    def load_pnnx_bin_as_tensor(self, archive, key, shape, dtype):
        fd, tmppath = tempfile.mkstemp()
        with os.fdopen(fd, 'wb') as tmpf, archive.open(key) as keyfile:
            tmpf.write(keyfile.read())
        m = np.memmap(tmppath, dtype=dtype, mode='r', shape=shape).copy()
        os.remove(tmppath)
        return torch.from_numpy(m)

    def forward(self, v_0):
        v_1 = self.convbn2d_0(v_0)
        v_2 = self.stem_2(v_1)
        v_3 = self.convbn2d_1(v_2)
        v_4 = self.stages_0_0_residual_2(v_3)
        v_5 = self.convbn2d_2(v_4)
        v_6 = (v_5 + v_2)
        v_7 = self.stages_0_0_relu(v_6)
        v_8 = self.convbn2d_3(v_7)
        v_9 = self.stages_0_1_residual_2(v_8)
        v_10 = self.convbn2d_4(v_9)
        v_11 = (v_10 + v_7)
        v_12 = self.stages_0_1_relu(v_11)
        v_13 = self.convbn2d_5(v_12)
        v_14 = self.stages_1_0_residual_2(v_13)
        v_15 = self.convbn2d_6(v_14)
        v_16 = self.convbn2d_7(v_12)
        v_17 = (v_15 + v_16)
        v_18 = self.stages_1_0_relu(v_17)
        v_19 = self.convbn2d_8(v_18)
        v_20 = self.stages_2_0_residual_2(v_19)
        v_21 = self.convbn2d_9(v_20)
        v_22 = self.convbn2d_10(v_18)
        v_23 = (v_21 + v_22)
        v_24 = self.stages_2_0_relu(v_23)
        v_25 = self.convbn2d_11(v_24)
        v_26 = self.stages_2_1_residual_2(v_25)
        v_27 = self.convbn2d_12(v_26)
        v_28 = (v_27 + v_24)
        v_29 = self.stages_2_1_relu(v_28)
        v_30 = self.convbn2d_13(v_29)
        v_31 = self.stages_2_2_residual_2(v_30)
        v_32 = self.convbn2d_14(v_31)
        v_33 = (v_32 + v_29)
        v_34 = self.stages_2_2_relu(v_33)
        v_35 = self.convbn2d_15(v_34)
        v_36 = self.stages_3_0_residual_2(v_35)
        v_37 = self.convbn2d_16(v_36)
        v_38 = self.convbn2d_17(v_34)
        v_39 = (v_37 + v_38)
        v_40 = self.stages_3_0_relu(v_39)
        v_41 = self.convbn2d_18(v_40)
        v_42 = self.stages_3_1_residual_2(v_41)
        v_43 = self.convbn2d_19(v_42)
        v_44 = (v_43 + v_40)
        v_45 = self.stages_3_1_relu(v_44)
        v_46 = self.pool(v_45)
        v_47 = torch.flatten(v_46, end_dim=-1, start_dim=1)
        v_48 = self.classifier(v_47)
        return v_48

def export_torchscript():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 64, 64, dtype=torch.float)

    mod = torch.jit.trace(net, v_0)
    mod.save("model_pnnx.py.pt")

def export_onnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 64, 64, dtype=torch.float)

    torch.onnx.export(net, v_0, "model_pnnx.py.onnx", export_params=True, operator_export_type=torch.onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK, opset_version=13, input_names=['in0'], output_names=['out0'])

def export_pnnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 64, 64, dtype=torch.float)

    import pnnx
    pnnx.export(net, "model_pnnx.py.pt", v_0)

def export_ncnn():
    export_pnnx()

@torch.no_grad()
def test_inference():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 3, 64, 64, dtype=torch.float)

    return net(v_0)

if __name__ == "__main__":
    print(test_inference())
