import os
import onnx
from ultralytics import YOLO

try:
    from rknn.api import RKNN
except ImportError:
    print("RKNN API not found, please make sure you run this script using the correct python environment.")
    exit(1)

import argparse

def main():
    parser = argparse.ArgumentParser(description="Convert YOLO11 to RKNN")
    parser.add_argument("--model", type=str, default="yolo11m", help="YOLO11 model name without extension (e.g., yolo11n, yolo11m)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image input size for model export")
    parser.add_argument("--max-calib", type=int, default=100, help="Max number of calibration images to use")
    parser.add_argument("--clips-dir", type=str, default="clips", help="Directory containing calibration clips")
    parser.add_argument("--quantization", type=str, default="i8", choices=["i8", "f16"], help="Quantization type (i8 or f16)")
    args = parser.parse_args()

    # 1. Download and export YOLO11
    model_name = args.model
    pt_path = f"{model_name}.pt"
    onnx_path = f"{model_name}.onnx"
    rknn_path = f"{model_name}-{args.imgsz}-{args.quantization}.rknn"
    
    print(f"Downloading and exporting {pt_path} with imgsz={args.imgsz}...")
    model = YOLO(pt_path)
    model.export(format="onnx", imgsz=args.imgsz)

    # Verify ONNX model shapes
    print("\nVerifying ONNX input/output shapes...")
    onnx_model = onnx.load(onnx_path)
    for inp in onnx_model.graph.input:
        shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        print(f"Input: {inp.name}, Shape: {shape}")
    for out in onnx_model.graph.output:
        shape = [dim.dim_value for dim in out.type.tensor_type.shape.dim]
        print(f"Output: {out.name}, Shape: {shape}")
    print()

    # 2. RKNN Compilation
    print("Compiling to RKNN...")
    rknn = RKNN(verbose=False)

    # Configure model for Frigate standard uint8 inputs
    # Frigate inputs tensor_input as RGB NHWC uint8.
    print('--> Config model')
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")

    print(f"--> Loading ONNX model: {onnx_path}")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print("Load ONNX model failed!")
        exit(ret)

    # Use a real subset dataset if available, otherwise create a dummy one
    # Use clips from the frigate clips folder for calibration
    dataset_path = 'dataset.txt'
    clips_dir = args.clips_dir
    
    if os.path.exists(clips_dir):
        print(f"Using clips from {clips_dir} for calibration...")
        import cv2
        import random
        random.seed(42)
        
        calib_dir = 'calib_data'
        os.makedirs(calib_dir, exist_ok=True)
        
        clips = []
        for f in os.listdir(clips_dir):
            if f.endswith(('.jpg', '.jpeg')):
                clip_path = os.path.join(clips_dir, f)
                img = cv2.imread(clip_path)
                if img is not None:
                    clean_path = os.path.join(calib_dir, f)
                    cv2.imwrite(clean_path, img)
                    clips.append(clean_path)
                    
        # Use up to args.max_calib valid clips for calibration
        if len(clips) > args.max_calib:
            clips = random.sample(clips, args.max_calib)
            
        with open(dataset_path, "w") as f:
            for clip in clips:
                f.write(clip + "\n")
        print(f"Added {len(clips)} valid clean clips to {dataset_path}")
    else:
        print("Creating dummy dataset for calibration...")
        import numpy as np
        import cv2
        dummy_img = np.random.randint(0, 256, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
        cv2.imwrite("dummy_calib.jpg", dummy_img)
        with open(dataset_path, "w") as f:
            f.write("dummy_calib.jpg\n")

    do_quant = args.quantization == "i8"
    print(f"--> Building RKNN model ({args.quantization} quantization)")
    ret = rknn.build(do_quantization=do_quant, dataset=dataset_path if do_quant else None)
    if ret != 0:
        print("Build RKNN model failed!")
        exit(ret)

    print(f"--> Exporting RKNN model: {rknn_path}")
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print("Export RKNN model failed!")
        exit(ret)

    rknn.release()
    print(f"\nSuccess! Conversion complete: {rknn_path}")

if __name__ == "__main__":
    main()
