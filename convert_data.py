import os
import shutil
from PIL import Image
from tqdm import tqdm

# Define classes
CLASSES = [
    "Straight_Knife",
    "Folding_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife"
]

CLASS_MAP = {cls: i for i, cls in enumerate(CLASSES)}

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def process_dataset(src_root, set_name, dst_root):
    img_dir = os.path.join(src_root, f"{set_name}_image")
    ann_dir = os.path.join(src_root, f"{set_name}_annotation")
    
    # Output directories
    out_img_dir = os.path.join(dst_root, "images", set_name)
    out_lbl_dir = os.path.join(dst_root, "labels", set_name)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)
    
    # Get list of annotations
    ann_files = [f for f in os.listdir(ann_dir) if f.endswith(".txt")]
    
    print(f"Processing {set_name} set: {len(ann_files)} files")
    
    for ann_file in tqdm(ann_files):
        file_id = os.path.splitext(ann_file)[0]
        img_file = f"{file_id}.jpg"
        src_img_path = os.path.join(img_dir, img_file)
        src_ann_path = os.path.join(ann_dir, ann_file)
        
        if not os.path.exists(src_img_path):
            print(f"Warning: Image not found for {ann_file}")
            continue
            
        # Get image size
        try:
            with Image.open(src_img_path) as img:
                w, h = img.size
        except Exception as e:
            print(f"Error reading image {src_img_path}: {e}")
            continue
            
        # Process annotations
        yolo_anns = []
        with open(src_ann_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                
                # Format: filename class xmin ymin xmax ymax
                # parts[0] is filename, parts[1] is class
                cls_name = parts[1]
                if cls_name not in CLASS_MAP:
                    continue
                
                cls_id = CLASS_MAP[cls_name]
                xmin = float(parts[2])
                ymin = float(parts[3])
                xmax = float(parts[4])
                ymax = float(parts[5])
                
                bbox = (xmin, ymin, xmax, ymax)
                bb = convert_box((w, h), bbox)
                yolo_anns.append(f"{cls_id} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}")
        
        # Save YOLO annotation
        if yolo_anns:
            dst_lbl_path = os.path.join(out_lbl_dir, f"{file_id}.txt")
            with open(dst_lbl_path, "w") as f:
                f.write("\n".join(yolo_anns))
                
            # Copy image
            dst_img_path = os.path.join(out_img_dir, img_file)
            shutil.copy2(src_img_path, dst_img_path)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(base_dir) # Parent of yolov3_project, i.e., EC
    
    # Source directories (assuming they are in EC/train and EC/test)
    train_src = os.path.join(root_dir, "train")
    test_src = os.path.join(root_dir, "test")
    
    # Destination directory (yolov3_project/dataset)
    dataset_dir = os.path.join(base_dir, "dataset")
    
    process_dataset(train_src, "train", dataset_dir)
    # Map 'test' source to 'val' destination for YOLO standard
    process_dataset(test_src, "test", dataset_dir) 
    
    # Rename 'test' folder in destination to 'val' if we want to stick to standard, 
    # but we can just configure data.yaml to point to 'test'.
    # Let's rename for convention.
    src_test_img = os.path.join(dataset_dir, "images", "test")
    dst_val_img = os.path.join(dataset_dir, "images", "val")
    src_test_lbl = os.path.join(dataset_dir, "labels", "test")
    dst_val_lbl = os.path.join(dataset_dir, "labels", "val")
    
    if os.path.exists(src_test_img):
        os.rename(src_test_img, dst_val_img)
    if os.path.exists(src_test_lbl):
        os.rename(src_test_lbl, dst_val_lbl)
        
    print("Conversion complete.")

if __name__ == "__main__":
    main()
