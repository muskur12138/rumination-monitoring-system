
from __future__ import annotations

import os
import yaml
import re
from ultralytics import YOLO


class YoloManager:
    def create_yaml(self, train_dir, val_dir, classes_str, save_name="auto_generated.yaml"):
        train_abs = os.path.abspath(train_dir)
        val_abs = os.path.abspath(val_dir)
        names = [n.strip() for n in classes_str.replace('，', ',').split(',') if n.strip()]
        names_dict = {i: n for i, n in enumerate(names)}

        data_config = {
            'train': train_abs,
            'val': val_abs,
            'nc': len(names),
            'names': names_dict
        }
        with open(save_name, 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, allow_unicode=True)
        return os.path.abspath(save_name)

    def train(self, model_path, yaml_path, epochs, batch, imgsz=640, project='runs/train', log_func=None):
        model = YOLO(model_path)
        model.train(data=yaml_path, epochs=epochs, batch=batch, imgsz=imgsz,
                    workers=0, project=project, name='gui_exp', exist_ok=True,
                    plots=False, verbose=(log_func is None))

        save_dir = str(getattr(model.trainer, 'save_dir', '')) or os.path.join(project, 'gui_exp')
        return os.path.abspath(os.path.join(save_dir, 'weights', 'best.pt'))

    def predict(self, model_path, source_dir, output_dir, conf=0.25):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型: {model_path}")

        model = YOLO(model_path)
        results = model.predict(
            source=source_dir,
            save=True,
            project=os.path.dirname(output_dir),
            name=os.path.basename(output_dir),
            exist_ok=True,
            conf=conf,
            stream=False
        )
        return results, model.names

    def preannotate(self, model_path, images_dir, labels_dir, conf=0.2,
                    log_func=None, progress_cb=None):

        model = YOLO(model_path)
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        imgs = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(exts))
        if not imgs:
            raise ValueError(f"目录下没有图片：{images_dir}")
        os.makedirs(labels_dir, exist_ok=True)

        total = len(imgs)
        written = total_boxes = no_det = skipped = 0
        all_conf = []
        if log_func:
            log_func(f"🧠 自动预标注：{total} 张图，置信度 {conf:g}")


        results = model.predict(source=images_dir, conf=conf, verbose=False,
                                save=False, stream=True)
        for i, r in enumerate(results):
            fname = os.path.basename(r.path)
            base = os.path.splitext(fname)[0]
            lbl_path = os.path.join(labels_dir, base + ".txt")
            if os.path.exists(lbl_path):
                skipped += 1
                if log_func:
                    log_func(f"  [{i + 1}/{total}] {fname}: 已有标签，跳过")
                continue
            boxes = r.boxes
            n = len(boxes) if boxes is not None else 0
            if n == 0:
                no_det += 1
                if log_func:
                    log_func(f"  [{i + 1}/{total}] {fname}: 无检出（保留未标注）")
            else:
                cls = boxes.cls.cpu().numpy()
                xywhn = boxes.xywhn.cpu().numpy()
                all_conf.extend(boxes.conf.cpu().tolist())
                with open(lbl_path, "w", encoding="utf-8") as f:
                    for c, b in zip(cls, xywhn):
                        f.write(f"{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n")
                written += 1
                total_boxes += n
                if log_func:
                    log_func(f"  [{i + 1}/{total}] {fname}: {n} 框")
            if progress_cb:
                progress_cb(int((i + 1) / total * 100))

        if log_func and all_conf:
            s = sorted(all_conf)
            lo, mid, hi = s[0], s[len(s) // 2], s[-1]
            log_func(f"  置信度分布：最低 {lo:.2f} / 中位 {mid:.2f} / 最高 {hi:.2f}（共 {len(s)} 框）")
        return written, total_boxes, no_det, skipped


def extract_img_index(path: str) -> int | None:

    filename = os.path.basename(path)
    match = re.search(r'mel_(\d+)', filename)
    return int(match.group(1)) if match else None


def merge_consecutive(indices):

    if not indices:
        return []
    indices = sorted(indices)
    events = []
    start = prev = indices[0]
    for x in indices[1:]:
        if x == prev + 1:
            prev = x
        else:
            events.append((start, prev))
            start = prev = x
    events.append((start, prev))
    return events
