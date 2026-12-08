import albumentations as A
import cv2
import numpy as np
import os
import glob

# 1. Setup the Augmentation Pipeline
augmentation_pipeline = A.Compose(
    [
        # Simulate different camera angles (Crucial for field work)
        A.Perspective(scale=(0.05, 0.1), p=0.5),
        # Simulate sunlight and shadows on the stone
        A.RandomShadow(
            num_shadows_lower=1, num_shadows_upper=3, shadow_dimension=5, p=0.7
        ),
        # Simulate surface erosion (Salt and Pepper / Gauss Noise)
        A.OneOf(
            [
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), per_channel=True),
            ],
            p=0.5,
        ),
        # Simulate weather-worn blurring
        A.MotionBlur(blur_limit=3, p=0.3),
        # Random lighting conditions
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.8),
    ]
)


def generate_stone_sample(char_img_path, texture_path):
    # Load clean character (Binary: White on Black)
    char_img = cv2.imread(char_img_path, cv2.IMREAD_GRAYSCALE)

    # Load a real stone texture
    stone_bg = cv2.imread(texture_path, cv2.IMREAD_GRAYSCALE)
    stone_bg = cv2.resize(stone_bg, (char_img.shape[1], char_img.shape[0]))

    # Step A: "Engrave" the character into the stone
    # We blend the character with the stone. Carved areas are usually darker
    # due to shadows or lighter due to dust.
    inv_char = cv2.bitwise_not(char_img)
    mask = char_img > 127

    # Create the 'engraved' look by darkening the stone where the character is
    stone_sample = stone_bg.copy()
    stone_sample[mask] = cv2.addWeighted(
        stone_bg[mask], 0.4, np.zeros_like(stone_bg[mask]), 0.6, 0
    ).flatten()

    # Step B: Apply the Albumentations pipeline
    augmented = augmentation_pipeline(image=stone_sample)["image"]

    return augmented


# Usage example:
# final_img = generate_stone_sample("data_set/1/char_1.png", "textures/granite_01.jpg")
# cv2.imwrite("synthetic_kalvettu.png", final_img)
