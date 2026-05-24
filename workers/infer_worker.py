from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort


DEFAULT_INPUT_SIZE = 640


def parse_args():
    parser = argparse.ArgumentParser(description="RT-DETRv4 ONNX inference worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--runtime", default="cpu", choices=["auto", "cpu", "cuda", "directml", "openvino"])
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--class-names", default="class0,class1,class2")
    parser.add_argument("--class-colors", default="0,0,255;0,255,0;255,0,0")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--json-out", required=True)
    return parser.parse_args()


def parse_class_names(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_class_colors(s: str) -> List[Tuple[int, int, int]]:
    colors = []
    for part in s.split(";"):
        vals = [int(x) for x in part.split(",") if x.strip()]
        if len(vals) == 3:
            colors.append((vals[0], vals[1], vals[2]))
    return colors or [(0, 255, 0)]


def choose_providers(runtime: str):
    available = ort.get_available_providers()

    def has(name: str) -> bool:
        return name in available

    if runtime == "auto":
        if has("CUDAExecutionProvider"):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "自动选择CUDA"
        if has("DmlExecutionProvider"):
            return ["DmlExecutionProvider", "CPUExecutionProvider"], "自动选择DirectML"
        if has("OpenVINOExecutionProvider"):
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], "自动选择OpenVINO"
        return ["CPUExecutionProvider"], "自动选择CPU"

    if runtime == "cuda":
        if has("CUDAExecutionProvider"):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "使用CUDA"
        return ["CPUExecutionProvider"], "当前runtime没有CUDAExecutionProvider，回退CPU"

    if runtime == "directml":
        if has("DmlExecutionProvider"):
            return ["DmlExecutionProvider", "CPUExecutionProvider"], "使用DirectML"
        return ["CPUExecutionProvider"], "当前runtime没有DmlExecutionProvider，回退CPU"

    if runtime == "openvino":
        if has("OpenVINOExecutionProvider"):
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], "使用OpenVINO"
        return ["CPUExecutionProvider"], "当前runtime没有OpenVINOExecutionProvider，回退CPU"

    return ["CPUExecutionProvider"], "使用CPU"


def create_session_options(runtime: str):
    sess_options = ort.SessionOptions()
    if runtime == "directml":
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return sess_options


def get_input_hw(input_shape) -> Tuple[int, int]:
    if len(input_shape) == 4:
        h = input_shape[2]
        w = input_shape[3]
        if isinstance(h, int) and isinstance(w, int):
            return h, w
    return DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE


def preprocess(image_bgr: np.ndarray, input_h: int, input_w: int):
    orig_h, orig_w = image_bgr.shape[:2]
    resized = cv2.resize(image_bgr, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img = rgb.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0).astype(np.float32)
    meta = {
        "orig_h": orig_h,
        "orig_w": orig_w,
        "input_h": input_h,
        "input_w": input_w,
        "boxes_already_original": False,
    }
    return img, meta


def _dtype_for_onnx_input(input_meta):
    t = str(getattr(input_meta, "type", "")).lower()
    if "int64" in t:
        return np.int64
    if "int32" in t:
        return np.int32
    if "float16" in t:
        return np.float16
    return np.float32


def build_input_feed(session_inputs, image_tensor: np.ndarray, meta: Dict[str, Any]):
    """
    兼容 RT-DETR / RT-DETRv4 常见双输入 ONNX：
    1. images
    2. orig_target_sizes

    orig_target_sizes 通常为 [[原图高, 原图宽]]，用于模型内部后处理把框还原到原图尺寸。
    """
    input_feed = {}
    used_orig_target_sizes = False

    # 优先找图像输入
    image_input_name = None
    for inp in session_inputs:
        name_low = inp.name.lower()
        shape = list(inp.shape)
        if (
            "image" in name_low
            or "images" in name_low
            or "input" in name_low
            or (len(shape) == 4)
        ):
            image_input_name = inp.name
            break

    if image_input_name is None:
        image_input_name = session_inputs[0].name

    for inp in session_inputs:
        name = inp.name
        name_low = name.lower()

        if name == image_input_name:
            input_feed[name] = image_tensor
            continue

        # RT-DETR 导出时常见第二输入：orig_target_sizes
        if "orig_target_sizes" in name_low or ("target" in name_low and "size" in name_low):
            dtype = _dtype_for_onnx_input(inp)
            input_feed[name] = np.array([[meta["orig_h"], meta["orig_w"]]], dtype=dtype)
            used_orig_target_sizes = True
            continue

        # 兜底：如果还有一个 [1,2] 输入，也当作原图尺寸
        shape = list(inp.shape)
        if len(shape) == 2 and (shape[-1] == 2 or str(shape[-1]).lower() in {"2", "none"}):
            dtype = _dtype_for_onnx_input(inp)
            input_feed[name] = np.array([[meta["orig_h"], meta["orig_w"]]], dtype=dtype)
            used_orig_target_sizes = True
            continue

        raise ValueError(
            f"遇到未知ONNX输入：name={inp.name}, shape={inp.shape}, type={inp.type}。"
            " 请把输入名称和shape发给我，我继续适配。"
        )

    # 如果用了 orig_target_sizes，RT-DETR 后处理通常已经输出原图坐标，不要二次缩放
    if used_orig_target_sizes:
        meta["boxes_already_original"] = True

    return input_feed, used_orig_target_sizes


def find_output_by_keywords(out_dict: Dict[str, np.ndarray], keywords: List[str]):
    for name, arr in out_dict.items():
        if any(k in name for k in keywords):
            return arr
    return None


def scale_box_to_original(box: np.ndarray, meta: Dict[str, Any]) -> List[float]:
    box = np.asarray(box, dtype=np.float32).copy()

    # 如果 ONNX 内部已经使用 orig_target_sizes 做了坐标还原，直接返回原图坐标
    if meta.get("boxes_already_original", False) and np.max(box) > 1.5:
        x1, y1, x2, y2 = box
        return [float(x1), float(y1), float(x2), float(y2)]

    orig_h, orig_w = meta["orig_h"], meta["orig_w"]
    input_h, input_w = meta["input_h"], meta["input_w"]

    if np.max(box) <= 1.5:
        x1, y1, x2, y2 = box
        return [
            float(x1 * orig_w),
            float(y1 * orig_h),
            float(x2 * orig_w),
            float(y2 * orig_h),
        ]

    scale_x = orig_w / input_w
    scale_y = orig_h / input_h
    x1, y1, x2, y2 = box
    return [
        float(x1 * scale_x),
        float(y1 * scale_y),
        float(x2 * scale_x),
        float(y2 * scale_y),
    ]


def parse_boxes_scores_labels(boxes, scores, labels, meta, conf_threshold):
    boxes = np.squeeze(np.asarray(boxes))
    scores = np.squeeze(np.asarray(scores))
    labels = np.squeeze(np.asarray(labels))

    if boxes.ndim == 1 and boxes.shape[0] == 4:
        boxes = boxes[None, :]
    if scores.ndim == 0:
        scores = scores[None]
    if labels.ndim == 0:
        labels = labels[None]

    n = min(len(boxes), len(scores), len(labels))
    detections = []
    for i in range(n):
        score = float(scores[i])
        if score < conf_threshold:
            continue
        detections.append({
            "box": scale_box_to_original(boxes[i], meta),
            "score": score,
            "label": int(labels[i]),
        })
    return detections


def try_parse_single_detection_output(arr, meta, conf_threshold):
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim != 2:
        return None

    # [N,6] = x1,y1,x2,y2,score,class_id
    if arr.shape[1] >= 6:
        detections = []
        for row in arr:
            score = float(row[4])
            if score < conf_threshold:
                continue
            detections.append({
                "box": scale_box_to_original(row[:4], meta),
                "score": score,
                "label": int(row[5]),
            })
        return detections

    return None


def try_parse_logits_boxes(outputs, meta, conf_threshold):
    candidate_logits = None
    candidate_boxes = None

    for out in outputs:
        squeezed = np.squeeze(np.asarray(out))
        if squeezed.ndim == 2 and squeezed.shape[-1] == 4:
            candidate_boxes = squeezed
        elif squeezed.ndim == 2 and squeezed.shape[-1] > 4:
            candidate_logits = squeezed

    if candidate_logits is None or candidate_boxes is None:
        return None
    if len(candidate_logits) != len(candidate_boxes):
        return None

    logits = candidate_logits
    boxes = candidate_boxes

    scores_all = 1.0 / (1.0 + np.exp(-logits))
    labels = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(labels)), labels]

    detections = []
    for i in range(len(boxes)):
        score = float(scores[i])
        if score < conf_threshold:
            continue

        box = boxes[i]
        if np.max(box) <= 1.5:
            x_c, y_c, bw, bh = box
            scaled_box = [
                (x_c - bw / 2.0) * meta["orig_w"],
                (y_c - bh / 2.0) * meta["orig_h"],
                (x_c + bw / 2.0) * meta["orig_w"],
                (y_c + bh / 2.0) * meta["orig_h"],
            ]
        else:
            scaled_box = scale_box_to_original(box, meta)

        detections.append({
            "box": [float(v) for v in scaled_box],
            "score": score,
            "label": int(labels[i]),
        })
    return detections


def postprocess(outputs, output_names, meta, conf_threshold):
    lower_names = [name.lower() for name in output_names]
    out_dict = {lower_names[i]: outputs[i] for i in range(len(outputs))}

    boxes_arr = find_output_by_keywords(out_dict, ["box"])
    scores_arr = find_output_by_keywords(out_dict, ["score"])
    labels_arr = find_output_by_keywords(out_dict, ["label", "class"])

    if boxes_arr is not None and scores_arr is not None and labels_arr is not None:
        return parse_boxes_scores_labels(boxes_arr, scores_arr, labels_arr, meta, conf_threshold)

    if len(outputs) == 1:
        parsed = try_parse_single_detection_output(outputs[0], meta, conf_threshold)
        if parsed is not None:
            return parsed

    parsed = try_parse_logits_boxes(outputs, meta, conf_threshold)
    if parsed is not None:
        return parsed

    output_shapes = [list(np.asarray(o).shape) for o in outputs]
    raise ValueError(
        "暂不支持当前ONNX输出格式。"
        f" 输出名称: {output_names}; 输出形状: {output_shapes}"
    )


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def draw_detections(image_bgr, detections, class_names, class_colors):
    out = image_bgr.copy()
    h, w = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        score = float(det["score"])
        label_id = int(det["label"])

        x1 = clamp(x1, 0, w - 1)
        y1 = clamp(y1, 0, h - 1)
        x2 = clamp(x2, 0, w - 1)
        y2 = clamp(y2, 0, h - 1)
        if x2 <= x1 or y2 <= y1:
            continue

        class_name = class_names[label_id] if 0 <= label_id < len(class_names) else f"class_{label_id}"
        color = class_colors[label_id % len(class_colors)] if class_colors else (0, 255, 0)
        label_text = f"{class_name} {score:.2f}"

        thickness = max(2, round((h + w) / 700))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, min(1.0, (h + w) / 1600))
        text_thickness = max(1, thickness - 1)
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thickness)

        text_x = x1
        text_y_top = y1 - th - baseline - 6
        text_y_bottom = y1

        if text_y_top < 0:
            bg_y1 = y1
            bg_y2 = min(y1 + th + baseline + 8, h - 1)
            text_y = min(y1 + th + 4, h - 1)
        else:
            bg_y1 = text_y_top
            bg_y2 = text_y_bottom
            text_y = y1 - baseline - 4

        if text_x + tw + 8 > w:
            text_x = max(0, w - tw - 8)

        bg_x1 = text_x
        bg_x2 = min(text_x + tw + 8, w - 1)

        cv2.rectangle(out, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(out, label_text, (text_x + 4, text_y), font, font_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)

    return out


def run():
    args = parse_args()
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        model_path = Path(args.model)
        image_path = Path(args.image)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not model_path.exists():
            raise FileNotFoundError(f"模型不存在：{model_path}")
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在：{image_path}")

        class_names = parse_class_names(args.class_names)
        class_colors = parse_class_colors(args.class_colors)

        providers, provider_message = choose_providers(args.runtime)
        sess_options = create_session_options(args.runtime)
        session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)

        input_metas = session.get_inputs()
        output_meta = session.get_outputs()

        # 找图像输入来确定输入尺寸
        image_input = None
        for inp in input_metas:
            name_low = inp.name.lower()
            shape = list(inp.shape)
            if "image" in name_low or "images" in name_low or len(shape) == 4:
                image_input = inp
                break
        if image_input is None:
            image_input = input_metas[0]

        input_h, input_w = get_input_hw(image_input.shape)

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise RuntimeError(f"无法读取图片：{image_path}")

        x, meta = preprocess(image_bgr, input_h, input_w)

        input_feed, used_orig_target_sizes = build_input_feed(input_metas, x, meta)
        outputs = session.run(None, input_feed)

        output_names = [o.name for o in output_meta]
        detections = postprocess(outputs, output_names, meta, args.conf)
        detections.sort(key=lambda d: float(d["score"]), reverse=True)

        result_img = draw_detections(image_bgr, detections, class_names, class_colors)
        result_path = output_dir / f"{image_path.stem}_detected.jpg"
        cv2.imwrite(str(result_path), result_img)

        data = {
            "ok": True,
            "runtime": args.runtime,
            "provider_message": provider_message,
            "available_providers": ort.get_available_providers(),
            "used_providers": session.get_providers(),
            "inputs": [
                {"name": i.name, "shape": list(i.shape), "type": i.type}
                for i in input_metas
            ],
            "input_feed_keys": list(input_feed.keys()),
            "used_orig_target_sizes": used_orig_target_sizes,
            "output_names": output_names,
            "output_shapes": [list(np.asarray(o).shape) for o in outputs],
            "result_image": str(result_path.resolve()),
            "detections": detections,
        }
        json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(data, ensure_ascii=False))

    except Exception as e:
        data = {
            "ok": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(data, ensure_ascii=False))
        raise


if __name__ == "__main__":
    run()
