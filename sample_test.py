import os
import random
import shutil
import yaml
import subprocess

def run_sample_test():
    # Paths
    project_root = "yolov3_project"
    val_images_dir = os.path.join(project_root, "dataset", "images", "val")
    val_labels_dir = os.path.join(project_root, "dataset", "labels", "val")
    
    sample_dir = os.path.join(project_root, "dataset", "sample_test")
    sample_images_dir = os.path.join(sample_dir, "images")
    sample_labels_dir = os.path.join(sample_dir, "labels")
    
    # Clean up previous sample
    if os.path.exists(sample_dir):
        shutil.rmtree(sample_dir)
    
    os.makedirs(sample_images_dir)
    os.makedirs(sample_labels_dir)
    
    # Select 20 random images
    all_images = [f for f in os.listdir(val_images_dir) if f.endswith('.jpg')]
    if len(all_images) < 20:
        print(f"Warning: Only {len(all_images)} images found. Using all.")
        selected_images = all_images
    else:
        selected_images = random.sample(all_images, 20)
        
    print(f"Selected {len(selected_images)} images for testing.")
    
    # Copy images and labels
    for img_file in selected_images:
        # Copy image
        shutil.copy(os.path.join(val_images_dir, img_file), os.path.join(sample_images_dir, img_file))
        
        # Copy label
        label_file = img_file.replace('.jpg', '.txt')
        src_label = os.path.join(val_labels_dir, label_file)
        if os.path.exists(src_label):
            shutil.copy(src_label, os.path.join(sample_labels_dir, label_file))
            
    # Create temporary data.yaml
    data_yaml_path = os.path.join(project_root, "data_sample.yaml")
    data_config = {
        'train': os.path.abspath(sample_images_dir), # Not used for val but required
        'val': os.path.abspath(sample_images_dir),
        'nc': 5,
        'names': ['Straight_Knife', 'Folding_Knife', 'Scissor', 'Utility_Knife', 'Multi-tool_Knife']
    }
    
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_config, f)
        
    # Run val.py
    print("Running validation on sample...")
    cmd = [
        "yolov3_env\\Scripts\\python",
        "yolov3_project/yolov3/val.py",
        "--weights", "yolov3_project/yolov3/runs/train/exp6/weights/best.pt",
        "--data", data_yaml_path,
        "--img", "320",
        "--conf", "0.25",
        "--iou", "0.45",
        "--project", "yolov3_project/sample_results",
        "--name", "accuracy_test",
        "--exist-ok"
    ]
    
    subprocess.run(cmd)
    
    print(f"Sample test completed. Results saved to yolov3_project/sample_results/accuracy_test")

if __name__ == "__main__":
    run_sample_test()
