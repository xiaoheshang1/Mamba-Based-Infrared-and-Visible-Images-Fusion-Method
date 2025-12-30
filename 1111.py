from PIL import Image
import numpy as np
img = Image.open('testdata/MSRS/vis/00004N.png').convert('RGB')
img_array = np.array(img)
print(img_array)  # 输出：某个像素的RGB值，如[255, 0, 0]表示红色
