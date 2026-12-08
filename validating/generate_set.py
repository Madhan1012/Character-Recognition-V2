import os
import cv2
import random
import glob
from fake_ocr import generate_stone_sample  # Import from your existing file


"""
Generate testing images using the images from the dataset and combining with the texture in the /texture folder to /test folder.
"""

# Configuration
DATASET_PATH = "data_set"  # Where your clean chars are
TEXTURES_PATH = "textures"  # Where your stone images are
OUTPUT_PATH = "test"  # Where to save the new images
NUM_IMAGES = 10  # How many to produce

# Create output dir if it doesn't exist
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

# Get list of all clean character images and all textures
all_char_paths = glob.glob(f"{DATASET_PATH}/**/*.png", recursive=True)
all_textures = glob.glob(f"{TEXTURES_PATH}/*.*")

if not all_textures:
    print("Error: Please add at least one stone image to the 'textures/' folder.")
else:
    print(f"Generating {NUM_IMAGES} weathered images...")

    # Pick 10 random characters to "weather"
    selected_chars = random.sample(all_char_paths, min(NUM_IMAGES, len(all_char_paths)))

    for i, char_path in enumerate(selected_chars):
        # Pick a random texture
        texture_path = random.choice(all_textures)

        # Apply the Stone Effect logic from fake_ocr.py
        try:
            weathered_img = generate_stone_sample(char_path, texture_path)

            # Save the result
            file_name = (
                f"test_{i}_class_{os.path.basename(os.path.dirname(char_path))}.png"
            )
            save_path = os.path.join(OUTPUT_PATH, file_name)
            cv2.imwrite(save_path, weathered_img)
            print(f"Saved: {save_path}")
        except Exception as e:
            print(f"Failed to process {char_path}: {e}")

print("\nDone! Check the 'test/' folder for your images.")
