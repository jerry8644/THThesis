import argparse
import os

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine four plot images into one 2x2 figure."
    )
    parser.add_argument(
        "--root",
        default="/Users/jerry/Desktop/THThesis/results",
        help="Root folder for the input images.",
    )
    parser.add_argument(
        "--filename",
        default="",
        help=(
            "Image filename inside each folder. If empty, use the folder name "
            "as the filename."
        ),
    )
    parser.add_argument(
        "--ext",
        default=".png",
        help="Extension used when filename is empty (default: .png).",
    )
    parser.add_argument(
        "--files",
        default="",
        help=(
            "Comma-separated image filenames matching the folder order. "
            "If set, overrides --filename and the folder-name default."
        ),
    )
    parser.add_argument(
        "--out",
        default="/Users/jerry/Desktop/THThesis/results/4in1.png",
        help="Output image path.",
    )
    return parser.parse_args()


def resolve_image_path(root: str, folder: str, filename: str):
    if os.path.isabs(filename):
        return filename

    candidates = [
        os.path.join(root, filename),
        os.path.join(root, folder, filename),
        os.path.join(root, folder, folder, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def main():
    args = parse_args()
    folders = [
        "iphone_walk_fast_60_sec",
        "iphone_walk_slow_60_sec",
        "iphone_walk_normal_60_sec",
        "iphone_walk_static_10_sec",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    per_folder_files = []
    if args.files:
        per_folder_files = [
            name.strip() for name in args.files.split(",") if name.strip()
        ]
        if len(per_folder_files) != len(folders):
            raise ValueError("--files must have 4 comma-separated filenames.")

    for idx, (ax, folder) in enumerate(zip(axes, folders)):
        if per_folder_files:
            filename = per_folder_files[idx]
        elif args.filename:
            filename = args.filename
        else:
            filename = folder + args.ext
        img_path = resolve_image_path(args.root, folder, filename)
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title(folder)
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
