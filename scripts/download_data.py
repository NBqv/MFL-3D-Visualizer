"""下载 MOST Wiedzy 公开数据集"""
import urllib.request
import zipfile
import os

DATA_URL = ("https://mostwiedzy.pl/pl/open-research-data/"
            "magnetic-flux-leakage-signals-of-far-side-defects-"
            "measured-with-different-velocities,511113322522325-0/"
            "download?_share=c626da9bd26a36ba")
OUTPUT_DIR = "data/far_side"
ZIP_PATH = "data/far_side_raw.zip"

def download_dataset():
    if os.path.exists(OUTPUT_DIR) and len(os.listdir(OUTPUT_DIR)) >= 6:
        print(f"数据集已存在: {OUTPUT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("正在下载数据集 (28.7 MB)...")
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH)

    print("解压中...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(OUTPUT_DIR)

    os.remove(ZIP_PATH)
    print(f"完成! 已保存到 {OUTPUT_DIR}")

if __name__ == "__main__":
    download_dataset()
