import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def plot_metrics(results_path, output_dir):
    # Read results
    try:
        df = pd.read_csv(results_path)
    except Exception as e:
        print(f"Error reading {results_path}: {e}")
        return

    # Clean column names (remove spaces)
    df.columns = [c.strip() for c in df.columns]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    sns.set_theme(style="whitegrid")
    
    # 1. Training Losses
    plt.figure(figsize=(12, 6))
    loss_cols = ['train/box_loss', 'train/obj_loss', 'train/cls_loss']
    # Melt for seaborn
    df_loss = df.melt(id_vars=['epoch'], value_vars=loss_cols, var_name='Loss Type', value_name='Value')
    sns.lineplot(data=df_loss, x='epoch', y='Value', hue='Loss Type', marker='o')
    plt.title('Training Losses over Epochs')
    plt.savefig(os.path.join(output_dir, 'training_losses.png'))
    plt.close()
    
    # 2. Validation Losses (if available)
    val_loss_cols = ['val/box_loss', 'val/obj_loss', 'val/cls_loss']
    if all(c in df.columns for c in val_loss_cols):
        plt.figure(figsize=(12, 6))
        df_val_loss = df.melt(id_vars=['epoch'], value_vars=val_loss_cols, var_name='Loss Type', value_name='Value')
        sns.lineplot(data=df_val_loss, x='epoch', y='Value', hue='Loss Type', marker='o')
        plt.title('Validation Losses over Epochs')
        plt.savefig(os.path.join(output_dir, 'validation_losses.png'))
        plt.close()

    # 3. Precision & Recall
    plt.figure(figsize=(12, 6))
    metric_cols = ['metrics/precision', 'metrics/recall']
    df_metrics = df.melt(id_vars=['epoch'], value_vars=metric_cols, var_name='Metric', value_name='Value')
    sns.lineplot(data=df_metrics, x='epoch', y='Value', hue='Metric', marker='o')
    plt.title('Precision and Recall over Epochs')
    plt.ylim(0, 1)
    plt.savefig(os.path.join(output_dir, 'precision_recall.png'))
    plt.close()

    # 4. mAP
    plt.figure(figsize=(12, 6))
    map_cols = ['metrics/mAP_0.5', 'metrics/mAP_0.5:0.95']
    df_map = df.melt(id_vars=['epoch'], value_vars=map_cols, var_name='Metric', value_name='Value')
    sns.lineplot(data=df_map, x='epoch', y='Value', hue='Metric', marker='o')
    plt.title('Mean Average Precision (mAP) over Epochs')
    plt.ylim(0, 1)
    plt.savefig(os.path.join(output_dir, 'map_scores.png'))
    plt.close()
    
    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    # Path to the latest experiment results
    # Adjust 'exp6' if needed based on your latest run
    results_file = "yolov3_project/yolov3/runs/train/exp6/results.csv"
    output_folder = "yolov3_project/evaluation_plots"
    
    if os.path.exists(results_file):
        plot_metrics(results_file, output_folder)
    else:
        print(f"Results file not found at {results_file}")
