#It converts Pascal VOC .xml annotations (used by DAWN and RTTS) and COCO/Cityscapes .json annotations (used by ACDC) into our 5-class YOLO format (person, bicycle, car, motorcycle, bus)

import os
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# Unified 5-class mapping across ACDC, DAWN, and RTTS
CLASS_MAP = {
    "person": 0, "pedestrian": 0, "rider": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3, "motorbike": 3,
    "bus": 4, "truck": 4
}

def convert_voc_xml(xml_dir, img_dir, out_img_dir, out_lbl_dir, prefix=""):
    """Converts DAWN and RTTS Pascal VOC XML annotations to unified 5-class YOLO .txt format."""
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    for xml_file in Path(xml_dir).glob("*.xml"):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find("size")
        w, h = float(size.find("width").text), float(size.find("height").text)
        if w == 0 or h == 0:
            continue

        yolo_lines = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text.strip().lower()
            if cls_name not in CLASS_MAP:
                continue
            cls_id = CLASS_MAP[cls_name]
            box = obj.find("bndbox")
            xmin, ymin = float(box.find("xmin").text), float(box.find("ymin").text)
            xmax, ymax = float(box.find("xmax").text), float(box.find("ymax").text)

            x_center = ((xmin + xmax) / 2.0) / w
            y_center = ((ymin + ymax) / 2.0) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

        if yolo_lines:
            stem = f"{prefix}{xml_file.stem}"
            for ext in [".jpg", ".png", ".jpeg"]:
                src_img = Path(img_dir) / f"{xml_file.stem}{ext}"
                if src_img.exists():
                    shutil.copy(src_img, Path(out_img_dir) / f"{stem}{ext}")
                    with open(Path(out_lbl_dir) / f"{stem}.txt", "w") as f:
                        f.write("\n".join(yolo_lines))
                    break

def convert_acdc_coco(json_path, img_root, out_img_dir, out_lbl_dir, prefix="acdc_"):
    """Converts ACDC COCO-format JSON annotations to unified 5-class YOLO .txt format."""
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    with open(json_path, "r") as f:
        data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"].lower() for c in data["categories"]}
    img_info = {img["id"]: img for img in data["images"]}
    anns_by_img = {}
    for ann in data["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    for img_id, info in img_info.items():
        w, h = float(info["width"]), float(info["height"])
        yolo_lines = []
        for ann in anns_by_img.get(img_id, []):
            cls_name = cat_id_to_name.get(ann["category_id"], "")
            if cls_name not in CLASS_MAP:
                continue
            cls_id = CLASS_MAP[cls_name]
            bx, by, bw, bh = ann["bbox"]
            x_center = (bx + bw / 2.0) / w
            y_center = (by + bh / 2.0) / h
            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw/w:.6f} {bh/h:.6f}")

        if yolo_lines:
            src_img = Path(img_root) / info["file_name"]
            if src_img.exists():
                stem = f"{prefix}{src_img.stem}"
                shutil.copy(src_img, Path(out_img_dir) / f"{stem}{src_img.suffix}")
                with open(Path(out_lbl_dir) / f"{stem}.txt", "w") as f:
                    f.write("\n".join(yolo_lines))

if __name__ == "__main__":
    print("Unified 5-Class Dataset Converter Ready.")
