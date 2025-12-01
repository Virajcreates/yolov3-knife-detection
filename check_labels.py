import os
from tqdm import tqdm

def check_labels(label_dir, num_classes):
    files = os.listdir(label_dir)
    print(f"Checking {len(files)} files in {label_dir}")
    
    invalid_files = []
    
    for f in tqdm(files):
        path = os.path.join(label_dir, f)
        with open(path, "r") as file:
            lines = file.readlines()
            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) != 5:
                    print(f"Invalid format in {f} line {i+1}: {line}")
                    invalid_files.append(f)
                    continue
                
                cls = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
                
                if cls < 0 or cls >= num_classes:
                    print(f"Invalid class {cls} in {f}")
                    invalid_files.append(f)
                
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    print(f"Invalid box {x} {y} {w} {h} in {f}")
                    invalid_files.append(f)
                    
    if invalid_files:
        print(f"Found {len(set(invalid_files))} invalid files.")
    else:
        print("All labels seem valid.")

if __name__ == "__main__":
    check_labels("yolov3_project/dataset/labels/train", 5)
    check_labels("yolov3_project/dataset/labels/val", 5)
