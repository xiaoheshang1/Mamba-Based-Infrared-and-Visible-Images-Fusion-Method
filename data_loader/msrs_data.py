import os
from PIL import Image
from torch.utils import data
from torchvision import transforms
from torch import nn as nn
import torch
import random
# from models.common import RGB2YCrCb

# to_tensor = transforms.Compose([transforms.ToTensor()])
to_tensor = transforms.Compose([transforms.ToTensor()])


def gradient(input):
    """
    求图像梯度, sobel算子
    :param input:
    :return:
    """

    filter1 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter2 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter1.weight.data = torch.tensor([
        [-1., 0., 1.],
        [-2., 0., 2.],
        [-1., 0., 1.]
    ]).reshape(1, 1, 3, 3).cuda()
    filter2.weight.data = torch.tensor([
        [1., 2., 1.],
        [0., 0., 0.],
        [-1., -2., -1.]
    ]).reshape(1, 1, 3, 3).cuda()

    g1 = filter1(input)
    g2 = filter2(input)
    image_gradient = torch.abs(g1) + torch.abs(g2)
    return image_gradient



def clamp(value, min=0., max=1.0):
    """
    将像素值强制约束在[0,1], 以免出现异常斑点
    :param value:
    :param min:
    :param max:
    :return:
    """
    return torch.clamp(value, min=min, max=max)


def RGB2YCrCb(rgb_image):
    """
    将RGB格式转换为YCrCb格式

    :param rgb_image: RGB格式的图像数据
    :return: Y, Cr, Cb
    """

    R = rgb_image[0:1]
    G = rgb_image[1:2]
    B = rgb_image[2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5

    Y = clamp(Y)
    Cr = clamp(Cr)
    Cb = clamp(Cb)
    return Y, Cb, Cr


def YCrCb2RGB(Y, Cb, Cr):
    """
    将YcrCb格式转换为RGB格式

    :param Y:
    :param Cb:
    :param Cr:
    :return:
    """
    ycrcb = torch.cat([Y, Cr, Cb], dim=0)
    C, W, H = ycrcb.shape
    im_flat = ycrcb.reshape(3, -1).transpose(0, 1)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).to(Y.device)
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).to(Y.device)
    temp = (im_flat + bias).mm(mat)
    out = temp.transpose(0, 1).reshape(C, W, H)
    out = clamp(out)
    return out




def YCrCb2RGB(Y, Cb, Cr):
    """
    将YcrCb格式转换为RGB格式

    :param Y:
    :param Cb:
    :param Cr:
    :return:
    """
    ycrcb = torch.cat([Y, Cr, Cb], dim=0)
    C, W, H = ycrcb.shape
    im_flat = ycrcb.reshape(3, -1).transpose(0, 1)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).to(Y.device)
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).to(Y.device)
    temp = (im_flat + bias).mm(mat)
    out = temp.transpose(0, 1).reshape(C, W, H)
    out = clamp(out)
    return out


class MSRS_data(data.Dataset):
    def __init__(self, data_dir, transform=to_tensor):
        super().__init__()
        dirname = os.listdir(data_dir)  # 获得TNO数据集的子目录
        for sub_dir in dirname:
            temp_path = os.path.join(data_dir, sub_dir)
            if sub_dir == 'ir':
                self.inf_path = temp_path  # 获得红外路径
            else:
                self.vis_path = temp_path  # 获得可见光路径

        self.name_list = os.listdir(self.inf_path)  # 获得子目录下的图片的名称
        self.transform = transform
        self.crop_size = 128 # 图片裁剪的尺寸，不裁剪无法训练，爆显存

    def __getitem__(self, index):
        name = self.name_list[index]  # 获得当前图片的名称

        inf_image = Image.open(os.path.join(self.inf_path, name)).convert('L')  # 获取红外图像
        vis_image = Image.open(os.path.join(self.vis_path, name))
        w, h = inf_image.size
        x = random.randint(0, w - self.crop_size)
        y = random.randint(0, h - self.crop_size)

        # 执行同步裁剪

        # inf_image = inf_image.crop((x, y, x + self.crop_size, y + self.crop_size))  # 测试的时候注释掉，不裁剪
        # vis_image = vis_image.crop((x, y, x + self.crop_size, y + self.crop_size))  # 测试的时候注释掉，不裁剪
        # 转换为灰度 训练编解码器的时候用灰度图
        # gray_img = vis_image.convert('L')


        inf_image = self.transform(inf_image)
        vis_image = self.transform(vis_image)
        #gray_img = self.transform(gray_img)

        vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(vis_image)
        return vis_image, vis_y_image, vis_cb_image, vis_cr_image, inf_image, name

        #return gray_img, inf_image, name

    def __len__(self):
        return len(self.name_list)


class TNO_data(data.Dataset):
    def __init__(self, data_dir, transform=to_tensor):
        super().__init__()
        dirname = os.listdir(data_dir)  # 获得TNO数据集的子目录
        for sub_dir in dirname:
            temp_path = os.path.join(data_dir, sub_dir)
            if sub_dir == 'ir':
                self.inf_path = temp_path  # 获得红外路径
            else:
                self.vis_path = temp_path  # 获得可见光路径

        self.name_list = os.listdir(self.inf_path)  # 获得子目录下的图片的名称
        self.transform = transform
        self.crop_size = 224 # 图片裁剪的尺寸，不裁剪无法训练，爆显存

    def __getitem__(self, index):
        name = self.name_list[index]  # 获得当前图片的名称
        inf_image = Image.open(os.path.join(self.inf_path, name)).convert('L')  # 获取红外图像
        vis_image = Image.open(os.path.join(self.vis_path, name))
        w, h = inf_image.size
        x = random.randint(0, w - self.crop_size)
        y = random.randint(0, h - self.crop_size)

        # 执行同步裁剪
        # inf_image = inf_image.crop((x, y, x + self.crop_size, y + self.crop_size))
        # vis_image = vis_image.crop((x, y, x + self.crop_size, y + self.crop_size))
        inf_image = self.transform(inf_image)
        vis_image = self.transform(vis_image)
        # vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(vis_image)
        return vis_image, inf_image, name

    def __len__(self):
        return len(self.name_list)


class MSRS_data(data.Dataset):
    # transform=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor()])
    def __init__(self, data_dir, transform=transforms.Compose([transforms.ToTensor()])):
        super().__init__()
        dirname = os.listdir(data_dir)  # 获得TNO数据集的子目录
        for sub_dir in dirname:
            temp_path = os.path.join(data_dir, sub_dir)
            if sub_dir == 'ir':
                self.inf_path = temp_path  # 获得红外路径
            else:
                self.vis_path = temp_path  # 获得可见光路径

        self.name_list = os.listdir(self.inf_path)  # 获得子目录下的图片的名称
        self.transform = transform
        self.crop_size = 128 # 图片裁剪的尺寸，不裁剪无法训练，爆显存

    def __getitem__(self, index):
        name = self.name_list[index]  # 获得当前图片的名称

        inf_image = Image.open(os.path.join(self.inf_path, name)).convert('L')  # 获取红外图像
        vis_image = Image.open(os.path.join(self.vis_path, name))
        w, h = inf_image.size
        x = random.randint(0, w - self.crop_size)
        y = random.randint(0, h - self.crop_size)

        # 执行同步裁剪

        # inf_image = inf_image.crop((x, y, x + self.crop_size, y + self.crop_size))  # 测试的时候注释掉，不裁剪
        # vis_image = vis_image.crop((x, y, x + self.crop_size, y + self.crop_size))  # 测试的时候注释掉，不裁剪
        # 转换为灰度 训练编解码器的时候用灰度图
        # gray_img = vis_image.convert('L')


        inf_image = self.transform(inf_image)
        vis_image = self.transform(vis_image)
        #gray_img = self.transform(gray_img)

        vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(vis_image)
        return vis_image, vis_y_image, vis_cb_image, vis_cr_image, inf_image, name

        #return gray_img, inf_image, name

    def __len__(self):
        return len(self.name_list)


class COCO_data(data.Dataset):
    def __init__(self, img_path_file, custom_transform=transforms.Compose([ transforms.Resize((192,192)),transforms.ToTensor()])):
        f = open(img_path_file, 'r')
        img_list = f.read().splitlines()
        f.close()

        self.img_list = img_list
        self.transform = custom_transform

    def __getitem__(self, index):
        img = Image.open(self.img_list[index]).convert('L')
        if self.transform:
            img = self.transform(img)

        return img

    def __len__(self):
        return len(self.img_list)