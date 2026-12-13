import numpy as np
import cv2
import cv2 as cv
from PIL import Image
import random
from torchvision.transforms import transforms


def compute(patch):
    patch = np.array(patch).astype(np.int64)
    diff_horizontal = np.sum(np.abs(patch[:, :-1, :] - patch[:, 1:, :]))
    diff_vertical = np.sum(np.abs(patch[:-1, :, :] - patch[1:, :, :]))
    diff_diagonal = np.sum(np.abs(patch[:-1, :-1, :] - patch[1:, 1:, :]))
    diff_diagonal += np.sum(np.abs(patch[1:, :-1, :] - patch[:-1, 1:, :]))
    res = diff_horizontal + diff_vertical + diff_diagonal
    return res.sum()


def bit_patch(img, img_height, bit_mode, patch_size, patch_mode):
    # Mathematically equivalent fast path for random patch sampling:
    # Picking 1 uniform random crop from 64 i.i.d. uniform random crops of the bit-plane
    # image has the exact same distribution and pixel values as cropping 1 patch first
    # and applying the per-pixel bit-plane scaling only to that 32x32 patch.
    if (
        bit_mode == "scaling"
        and patch_mode not in ("max", "min")
        and isinstance(img, Image.Image)
    ):
        w, h = img.size
        if min(h, w) >= patch_size:
            top = random.randint(0, h - patch_size)
            left = random.randint(0, w - patch_size)
            patch_img = img.crop((left, top, left + patch_size, top + patch_size))
            patch_np = ((np.asarray(patch_img, dtype=np.uint8) & 0x07) * (255 // 7)).astype(np.uint8)
            return cv2.resize(patch_np, (img_height, img_height))

    img_np = np.asarray(img)
    if bit_mode == "scaling":
        combined_image = ((img_np & 0x07) * (255 // 7)).astype(np.uint8)
    elif bit_mode == "thresholding":
        combined_image = img_np  # To be modified
    else:
        raise ValueError(f"Unsupported bit_mode: {bit_mode}")

    h, w, _ = combined_image.shape
    combined_image = Image.fromarray(combined_image)
    min_len = min(h, w)
    if min_len < patch_size:
        rz = transforms.Resize((img_height, img_height))
        combined_image = rz(combined_image)
    num_patch = (img_height // patch_size) ** 2
    patch_list = []
    rp = transforms.RandomCrop(patch_size)
    for _ in range(num_patch):
        patch_list.append(rp(combined_image))

    if patch_mode == "max":
        patch_list.sort(key=lambda x: compute(x), reverse=True)
        selected_patch = patch_list[0]
    elif patch_mode == "min":
        patch_list.sort(key=lambda x: compute(x), reverse=False)
        selected_patch = patch_list[0]
    else:
        selected_patch = random.choice(patch_list)

    patch_np = np.array(selected_patch)
    return cv2.resize(patch_np, (img_height, img_height))
