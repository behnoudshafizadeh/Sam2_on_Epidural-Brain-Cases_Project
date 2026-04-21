import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
data_dir = "."

# Test data paths
test_images_dir = os.path.join(data_dir, "images", "val_images")
test_masks_dir = os.path.join(data_dir, "masks", "val_masks")

# Model configuration
sam2_checkpoint = "sam2_hiera_small.pt"
model_cfg = "sam2_hiera_s.yaml"

# Fine-tuned model weights
FINE_TUNED_MODEL_WEIGHTS = "fine_tune_checkpoints/fine_tuned_sam2_final.pth"

# Inference parameters
NUM_POINTS = 30  # Number of points to sample per segment
OUTPUT_DIR = "inference_results"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def read_image(image_path, mask_path):
    """
    Read and resize image and mask to max dimension of 1024
    
    Args:
        image_path: Path to input image
        mask_path: Path to ground truth mask
        
    Returns:
        img: Resized RGB image
        mask: Resized mask
    """
    img = cv2.imread(image_path)[..., ::-1]  # Convert BGR to RGB
    mask = cv2.imread(mask_path, 0)
    
    # Calculate resize ratio (max dimension = 1024)
    r = np.min([1024 / img.shape[1], 1024 / img.shape[0]])
    
    # Resize image and mask
    img = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)))
    mask = cv2.resize(mask, (int(mask.shape[1] * r), int(mask.shape[0] * r)), 
                     interpolation=cv2.INTER_NEAREST)
    
    return img, mask


def get_points(mask, num_points):
    """
    Sample random points inside the mask
    
    Args:
        mask: Binary mask
        num_points: Number of points to sample
        
    Returns:
        points: Array of sampled points with shape (num_points, 1, 2)
    """
    points = []
    coords = np.argwhere(mask > 0)
    
    if len(coords) == 0:
        return np.array([])
    
    for i in range(num_points):
        yx = np.array(coords[np.random.randint(len(coords))])
        points.append([[yx[1], yx[0]]])  # [x, y] format
    
    return np.array(points)


def calculate_iou(pred_mask, gt_mask):
    """Calculate Intersection over Union (IoU)"""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    
    if union == 0:
        return 0.0
    
    return intersection / union


def calculate_dice(pred_mask, gt_mask):
    """Calculate Dice coefficient"""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    
    if (pred_mask.sum() + gt_mask.sum()) == 0:
        return 0.0
    
    return 2 * intersection / (pred_mask.sum() + gt_mask.sum())


def process_single_image(predictor, image_path, mask_path, num_points, output_dir):
    """
    Process a single image and save results
    
    Args:
        predictor: SAM2 predictor
        image_path: Path to input image
        mask_path: Path to ground truth mask
        num_points: Number of points to sample
        output_dir: Directory to save results
        
    Returns:
        iou_score: IoU metric
        dice_score: Dice metric
    """
    # Load image and mask
    image, mask = read_image(image_path, mask_path)
    
    # Generate random points from the ground truth mask
    input_points = get_points(mask, num_points)
    
    if len(input_points) == 0:
        print(f"  WARNING: No foreground pixels in {os.path.basename(image_path)}")
        return 0.0, 0.0
    
    # Perform inference
    with torch.no_grad():
        predictor.set_image(image)
        masks, scores, logits = predictor.predict(
            point_coords=input_points,
            point_labels=np.ones([input_points.shape[0], 1])
        )
    
    # Process predicted masks
    np_masks = np.array(masks[:, 0])
    np_scores = scores[:, 0]
    sorted_masks = np_masks[np.argsort(np_scores)][::-1]
    
    # Combine masks to create final segmentation map
    seg_map = np.zeros_like(sorted_masks[0], dtype=np.uint8)
    occupancy_mask = np.zeros_like(sorted_masks[0], dtype=bool)
    
    for i in range(sorted_masks.shape[0]):
        mask_pred = sorted_masks[i]
        
        # Skip if overlap is too high (>15%)
        if mask_pred.sum() > 0 and (mask_pred * occupancy_mask).sum() / mask_pred.sum() > 0.15:
            continue
        
        mask_bool = mask_pred.astype(bool)
        mask_bool[occupancy_mask] = False
        seg_map[mask_bool] = i + 1
        occupancy_mask[mask_bool] = True
    
    # Calculate metrics
    final_pred_mask = seg_map > 0
    gt_mask = mask > 0
    
    iou_score = calculate_iou(final_pred_mask, gt_mask)
    dice_score = calculate_dice(final_pred_mask, gt_mask)
    
    # Visualization
    fig = plt.figure(figsize=(18, 6))
    
    # Original image with points
    plt.subplot(1, 3, 1)
    plt.title('Test CT Image')
    plt.imshow(image)
    for point in input_points[:, 0, :]:
        plt.plot(point[0], point[1], 'r.', markersize=5)
    plt.axis('off')
    
    # Ground truth mask
    plt.subplot(1, 3, 2)
    plt.title('Ground Truth Mask')
    plt.imshow(mask, cmap='gray')
    plt.axis('off')
    
    # Predicted segmentation
    plt.subplot(1, 3, 3)
    plt.title(f'Predicted Segmentation\nIoU: {iou_score:.3f} | Dice: {dice_score:.3f}')
    plt.imshow(seg_map, cmap='jet')
    plt.axis('off')
    
    plt.tight_layout()
    
    # Save figure
    image_name = os.path.basename(image_path).split('.')[0]
    save_path = os.path.join(output_dir, f"inference_{image_name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return iou_score, dice_score


# ============================================================
# PREPARE TEST DATA
# ============================================================

test_data = []
test_image_files = sorted(os.listdir(test_images_dir))
test_mask_files = sorted(os.listdir(test_masks_dir))

for img_name, mask_name in zip(test_image_files, test_mask_files):
    test_data.append({
        "image": os.path.join(test_images_dir, img_name),
        "annotation": os.path.join(test_masks_dir, mask_name)
    })

print("=" * 70)
print("SAM2 Batch Inference - Epidural Hemorrhage Detection")
print("=" * 70)
print(f"Test samples: {len(test_data)}")
print(f"Model weights: {FINE_TUNED_MODEL_WEIGHTS}")
print(f"Points per sample: {NUM_POINTS}")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 70)

# ============================================================
# LOAD FINE-TUNED MODEL
# ============================================================

print("\nLoading fine-tuned SAM2 model...")

# Check if model weights exist
if not os.path.exists(FINE_TUNED_MODEL_WEIGHTS):
    print(f"ERROR: Model weights '{FINE_TUNED_MODEL_WEIGHTS}' not found!")
    print("Please specify the correct checkpoint file.")
    exit(1)

# Build SAM2 model
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device="cuda")
predictor = SAM2ImagePredictor(sam2_model)

# Load fine-tuned weights
predictor.model.load_state_dict(torch.load(FINE_TUNED_MODEL_WEIGHTS))
predictor.model.eval()  # Set to evaluation mode

print("✓ Model loaded successfully\n")

# ============================================================
# BATCH INFERENCE ON ALL TEST SAMPLES
# ============================================================

print(f"Processing {len(test_data)} test samples...\n")

all_iou_scores = []
all_dice_scores = []

# Process each test sample with progress bar
for idx, sample in enumerate(tqdm(test_data, desc="Inference Progress")):
    image_path = sample['image']
    mask_path = sample['annotation']
    
    try:
        iou_score, dice_score = process_single_image(
            predictor, 
            image_path, 
            mask_path, 
            NUM_POINTS, 
            OUTPUT_DIR
        )
        
        all_iou_scores.append(iou_score)
        all_dice_scores.append(dice_score)
        
    except Exception as e:
        print(f"\nERROR processing {os.path.basename(image_path)}: {str(e)}")
        continue

# ============================================================
# CALCULATE AND SAVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
print(f"Total samples processed: {len(all_iou_scores)}")
print(f"\nMetrics:")
print(f"  Mean IoU:        {np.mean(all_iou_scores):.4f} ± {np.std(all_iou_scores):.4f}")
print(f"  Median IoU:      {np.median(all_iou_scores):.4f}")
print(f"  Mean Dice:       {np.mean(all_dice_scores):.4f} ± {np.std(all_dice_scores):.4f}")
print(f"  Median Dice:     {np.median(all_dice_scores):.4f}")
print("=" * 70)

# Save statistics to file
stats_file = os.path.join(OUTPUT_DIR, "inference_statistics.txt")
with open(stats_file, 'w') as f:
    f.write("SAM2 Inference Statistics - Epidural Hemorrhage Detection\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Total samples processed: {len(all_iou_scores)}\n")
    f.write(f"Model weights: {FINE_TUNED_MODEL_WEIGHTS}\n")
    f.write(f"Points per sample: {NUM_POINTS}\n\n")
    f.write("Metrics:\n")
    f.write(f"  Mean IoU:        {np.mean(all_iou_scores):.4f} ± {np.std(all_iou_scores):.4f}\n")
    f.write(f"  Median IoU:      {np.median(all_iou_scores):.4f}\n")
    f.write(f"  Min IoU:         {np.min(all_iou_scores):.4f}\n")
    f.write(f"  Max IoU:         {np.max(all_iou_scores):.4f}\n\n")
    f.write(f"  Mean Dice:       {np.mean(all_dice_scores):.4f} ± {np.std(all_dice_scores):.4f}\n")
    f.write(f"  Median Dice:     {np.median(all_dice_scores):.4f}\n")
    f.write(f"  Min Dice:        {np.min(all_dice_scores):.4f}\n")
    f.write(f"  Max Dice:        {np.max(all_dice_scores):.4f}\n\n")
    
    # Individual results
    f.write("\nIndividual Results:\n")
    f.write("-" * 70 + "\n")
    f.write(f"{'Image':<30} {'IoU':>10} {'Dice':>10}\n")
    f.write("-" * 70 + "\n")
    for idx, sample in enumerate(test_data):
        img_name = os.path.basename(sample['image'])
        if idx < len(all_iou_scores):
            f.write(f"{img_name:<30} {all_iou_scores[idx]:>10.4f} {all_dice_scores[idx]:>10.4f}\n")

print(f"\n✓ Statistics saved to: {stats_file}")

# Create box plot of metrics
plt.figure(figsize=(10, 6))

plt.subplot(1, 2, 1)
plt.boxplot(all_iou_scores)
plt.ylabel('IoU Score')
plt.title(f'IoU Distribution\nMean: {np.mean(all_iou_scores):.3f}')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.boxplot(all_dice_scores)
plt.ylabel('Dice Score')
plt.title(f'Dice Distribution\nMean: {np.mean(all_dice_scores):.3f}')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plot_save_path = os.path.join(OUTPUT_DIR, "metrics_distribution.png")
plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ Metrics distribution plot saved to: {plot_save_path}")
print(f"\n✓ All {len(all_iou_scores)} inference results saved to: {OUTPUT_DIR}")
print("=" * 70)
