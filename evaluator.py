import cv2
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim
from scipy.signal import convolve2d
from sklearn.metrics import mutual_info_score
from tqdm import tqdm

class FusionEvaluator:
    # Qabf模型参数
    Qabf_params = {
        'L': 1, 'Tg': 0.9994, 'kg': -15, 'Dg': 0.5,
        'Ta': 0.9879, 'ka': -22, 'Da': 0.8
    }

    @staticmethod
    def EN(img):
        """信息熵计算"""
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist[hist > 0] / img.size
        return -np.sum(hist * np.log2(hist))

    @staticmethod
    def SD(img):
        """标准差计算"""
        return np.std(img)

    @staticmethod
    def SF(img):
        """空间频率计算"""
        rf = np.mean(np.sqrt((img[:, 1:] - img[:, :-1]) ** 2))
        cf = np.mean(np.sqrt((img[1:, :] - img[:-1, :]) ** 2))
        return np.sqrt(rf ** 2 + cf ** 2)

    @staticmethod
    def MI(imgA, imgB, imgF):
        """互信息计算"""
        mi_af = mutual_info_score(imgF.ravel(), imgA.ravel())
        mi_bf = mutual_info_score(imgF.ravel(), imgB.ravel())
        return mi_af + mi_bf

    @staticmethod
    def SCD(imgA, imgB, imgF):
        """差异相关性总和"""
        diff_FA = imgF - imgA
        diff_FB = imgF - imgB
        scd_A = np.corrcoef(imgB.ravel(), diff_FA.ravel())[0, 1]
        scd_B = np.corrcoef(imgA.ravel(), diff_FB.ravel())[0, 1]
        return scd_A + scd_B

    @staticmethod
    def VIF(img_ref, img_fus):
        """视觉保真度计算（简化版）"""
        sigma_nsq = 2
        num = den = 0
        for scale in range(1, 5):
            N = 2 ** (4 - scale + 1) + 1
            win = cv2.getGaussianKernel(N, N / 5)
            win = np.outer(win, win.T)

            if scale > 1:
                img_ref = cv2.resize(img_ref, None, fx=0.5, fy=0.5)
                img_fus = cv2.resize(img_fus, None, fx=0.5, fy=0.5)

            mu_ref = convolve2d(img_ref, win, mode='valid')
            mu_fus = convolve2d(img_fus, win, mode='valid')
            sigma_ref = convolve2d(img_ref ** 2, win, mode='valid') - mu_ref ** 2
            sigma_fus = convolve2d(img_fus ** 2, win, mode='valid') - mu_fus ** 2
            sigma_ref_fus = convolve2d(img_ref * img_fus, win, mode='valid') - mu_ref * mu_fus

            g = sigma_ref_fus / (sigma_ref + 1e-10)
            sv_sq = sigma_fus - g * sigma_ref_fus
            log_input = 1 + g ** 2 * sigma_ref / (sv_sq + sigma_nsq)
            log_input = np.clip(log_input, a_min=1e-10, a_max=None)  # 限制最小值
            num += np.sum(np.log(log_input))
            den += np.sum(np.log(1 + sigma_ref / sigma_nsq))
        return num / den if den != 0 else 0

    @classmethod
    def Qabf(cls, imgA, imgB, imgF):
        """基于梯度的融合性能"""

        def get_grad(img):
            sobel_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
            return np.sqrt(sobel_x ** 2 + sobel_y ** 2), np.arctan2(sobel_y, sobel_x)

        gA, aA = get_grad(imgA)
        gB, aB = get_grad(imgB)
        gF, aF = get_grad(imgF)

        QAF = cls._calc_Q(gA, aA, gF, aF)
        QBF = cls._calc_Q(gB, aB, gF, aF)
        return (np.sum(QAF * gA) + np.sum(QBF * gB)) / (np.sum(gA) + np.sum(gB))

    @classmethod
    def _calc_Q(cls, gX, aX, gF, aF):
        """Qabf辅助计算"""
        # 修改梯度计算逻辑，添加极小值epsilon避免除零
        epsilon = 1e-6
        G = np.where(gX > gF, gF / (gX + epsilon), (gX + epsilon) / (gF + epsilon))
        #G = np.where(gX > gF, gF / gX, gX / gF)
        A = 1 - np.abs(aX - aF) / (np.pi / 2)

        Qg = cls.Qabf_params['Tg'] / (1 + np.exp(cls.Qabf_params['kg'] * (G - cls.Qabf_params['Dg'])))
        Qa = cls.Qabf_params['Ta'] / (1 + np.exp(cls.Qabf_params['ka'] * (A - cls.Qabf_params['Da'])))
        return Qg * Qa


def batch_evaluate(ir_dir, vi_dir, fus_dir):
    """批量评估主函数"""
    metrics = ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM']
    results = {m: [] for m in metrics}

    # 遍历测试集
    filenames = sorted(os.listdir(fus_dir))
    for fname in tqdm(filenames, desc='Processing'):
        # 读取图像（自动转为灰度）
        ir = cv2.imread(os.path.join(ir_dir, fname), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        vi = cv2.imread(os.path.join(vi_dir, fname), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        fus = cv2.imread(os.path.join(fus_dir, fname), cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # 计算指标
        results['EN'].append(FusionEvaluator.EN(fus))
        results['SD'].append(FusionEvaluator.SD(fus))
        results['SF'].append(FusionEvaluator.SF(fus))
        results['MI'].append(FusionEvaluator.MI(ir, vi, fus))
        results['SCD'].append(FusionEvaluator.SCD(ir, vi, fus))
        results['VIF'].append(FusionEvaluator.VIF(ir, fus) + FusionEvaluator.VIF(vi, fus))
        results['Qabf'].append(FusionEvaluator.Qabf(ir, vi, fus))
        # 根据图像数据类型设置data_range
        if fus.dtype == np.uint8:
            data_range = 255
        else:  # 假设是归一化的浮点图像[0,1]
            data_range = 1.0

        # 修改SSIM调用方式
        ssim_ir = ssim(ir, fus, data_range=data_range)
        ssim_vi = ssim(vi, fus, data_range=data_range)
        results['SSIM'].append((ssim_ir + ssim_vi) * 0.5)

    # 计算平均值
    avg_results = {m: np.mean(vals) for m, vals in results.items()}
    return avg_results


if __name__ == '__main__':
    # 参数配置
    ir_dir = r'E:\train_data\MSRS\test\ir'  # 红外图像目录
    vi_dir = r'E:\train_data\MSRS\test\vi'  # 可见光图像目录
    fus_dir = r'results/2nd_MSRS'  # 融合结果目录

    # 运行评估
    avg_metrics = batch_evaluate(ir_dir, vi_dir, fus_dir)

    # 打印结果
    print("\n评估结果平均值：")
    for metric, value in avg_metrics.items():
        print(f"{metric}: {value:.4f}")