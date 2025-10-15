import os
import shutil

# ========= CONFIG =========
SOURCE_DIR = "street_data"
DEST_ROOT = "organized_images"


def organize_images(source_dir, dest_root):
    if not os.path.exists(dest_root):
        os.makedirs(dest_root)

    for filename in os.listdir(source_dir):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')):
            continue

        prefix = filename.split('_')[0].split('-')[0].lower()

        target_folder = os.path.join(dest_root, f"{prefix}_images")

        os.makedirs(target_folder, exist_ok=True)

        src_path = os.path.join(source_dir, filename)
        dest_path = os.path.join(target_folder, filename)

        shutil.move(src_path, dest_path)
        print(f"📦 Moved: {filename} → {target_folder}")

    print("\n✅ Done organizing images!")

if __name__ == "__main__":
    organize_images(SOURCE_DIR, DEST_ROOT)
