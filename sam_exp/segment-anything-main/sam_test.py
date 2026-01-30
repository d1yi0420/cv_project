import cv2
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 1. 加载图片
image = cv2.imread("../testapple.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. 加载 SAM 模型
sam = sam_model_registry["vit_b"](
    checkpoint="sam_vit_b_01ec64.pth"
)

mask_generator = SamAutomaticMaskGenerator(sam)

# 3. 生成分割结果
masks = mask_generator.generate(image)

# 4. 显示其中一个分割结果

for mask in masks[:5]:
    plt.imshow(mask["segmentation"], alpha=0.3)

plt.savefig("sam_result.png", dpi=300, bbox_inches="tight")
print("结果已保存为 sam_result.png")




