import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import torch


# Path to the dataset folder (current directory since you're already in segment-anything-2)
data_dir = "."  # or you can use os.getcwd()

# Define paths for train and validation folders
train_images_dir = os.path.join(data_dir, "images", "train_images")
val_images_dir = os.path.join(data_dir, "images", "val_images")
train_masks_dir = os.path.join(data_dir, "masks", "train_masks")
val_masks_dir = os.path.join(data_dir, "masks", "val_masks")

# Create visualization directory
visualization_dir = os.path.join(data_dir, "visualizations")
os.makedirs(visualization_dir, exist_ok=True)

# CONFIGURATION: Number of points to sample per object
POINTS_PER_OBJECT = 5  # Adjust this value (recommended: 3-10)

def read_batch(image_path, mask_path, num_points_per_object=POINTS_PER_OBJECT, 
               save_visualization=False, save_path=None):
    """
    Read an image and its corresponding mask, and generate multiple point prompts
    
    Args:
        image_path: Path to the input image
        mask_path: Path to the annotation mask
        num_points_per_object: Number of points to sample from each object (default: 5)
        save_visualization: Whether to save visualization
        save_path: Path to save the visualization
        
    Returns:
        img: The loaded image
        binary_mask: Combined binary mask (transposed)
        points: Sampled points from the mask (expanded) - multiple points per object
        num_masks: Number of unique objects
    """
    # Load image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Load annotation mask
    ann_map = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Initialize a single binary mask
    binary_mask = np.zeros_like(ann_map, dtype=np.uint8)
    points = []
    
    # Get binary masks and combine them into a single mask
    inds = np.unique(ann_map)[1:]  # Skip the background (index 0)
    
    # First, create the combined binary mask
    for ind in inds:
        mask = (ann_map == ind).astype(np.uint8)
        binary_mask = np.maximum(binary_mask, mask)
    
    # Sample MULTIPLE points from EACH individual object mask
    for ind in inds:
        # Create individual mask for this object
        individual_mask = (ann_map == ind).astype(np.uint8)
        
        # Erode this individual mask to avoid boundary points
        eroded_individual = cv2.erode(individual_mask, np.ones((5, 5), np.uint8), iterations=1)
        
        # Get coordinates from this specific object
        coords = np.argwhere(eroded_individual > 0)
        
        if len(coords) == 0:
            # If erosion removed all pixels, use non-eroded mask
            coords = np.argwhere(individual_mask > 0)
        
        if len(coords) > 0:
            # Sample multiple random points from this object
            num_points_to_sample = min(num_points_per_object, len(coords))
            
            # Randomly select indices without replacement
            selected_indices = np.random.choice(len(coords), 
                                               size=num_points_to_sample, 
                                               replace=False)
            
            for idx in selected_indices:
                yx = coords[idx]
                points.append([yx[1], yx[0]])  # Convert to [x, y] format
    
    points = np.array(points)
    
    # Save visualization if requested
    if save_visualization and save_path:
        plt.figure(figsize=(15, 5))
        
        # Original Image
        plt.subplot(1, 3, 1)
        plt.title('Original CT Image')
        plt.imshow(img)
        plt.axis('off')
        
        # Segmentation Mask (binary_mask)
        plt.subplot(1, 3, 2)
        plt.title('Epidural Hemorrhage Mask')
        plt.imshow(binary_mask, cmap='gray')
        plt.axis('off')
        
        # Mask with Points
        plt.subplot(1, 3, 3)
        plt.title(f'Mask with {len(points)} Training Point(s)')
        plt.imshow(binary_mask, cmap='gray')
        
        # Plot all points
        if len(points) > 0:
            # Use different colors to distinguish points
            colors = plt.cm.rainbow(np.linspace(0, 1, len(points)))
            
            for i, point in enumerate(points):
                plt.scatter(point[0], point[1], c=[colors[i]], s=100, 
                           edgecolors='white', linewidths=2, marker='o',
                           label=f'Point {i+1}' if i < 5 else '')  # Limit legend entries
            
            # Only show legend if not too many points
            if len(points) <= 10:
                plt.legend(loc='upper right', fontsize=7, ncol=2)
            else:
                plt.text(0.98, 0.98, f'{len(points)} points', 
                        transform=plt.gca().transAxes,
                        verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                        fontsize=10)
        
        plt.axis('off')
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    
    # Expand dimensions and transpose
    binary_mask = np.expand_dims(binary_mask, axis=-1)  # Now shape is (H, W, 1)
    binary_mask = binary_mask.transpose((2, 0, 1))  # Now shape is (1, H, W)
    points = np.expand_dims(points, axis=1)  # Now shape is (num_points, 1, 2)
    
    # Return the image, binarized mask, points, and number of masks
    return img, binary_mask, points, len(inds)


# Prepare the training data list
train_data = []
train_image_files = sorted(os.listdir(train_images_dir))
train_mask_files = sorted(os.listdir(train_masks_dir))

for img_name, mask_name in zip(train_image_files, train_mask_files):
    train_data.append({
        "image": os.path.join(train_images_dir, img_name),
        "annotation": os.path.join(train_masks_dir, mask_name)
    })

# Prepare the validation data list
val_data = []
val_image_files = sorted(os.listdir(val_images_dir))
val_mask_files = sorted(os.listdir(val_masks_dir))

for img_name, mask_name in zip(val_image_files, val_mask_files):
    val_data.append({
        "image": os.path.join(val_images_dir, img_name),
        "annotation": os.path.join(val_masks_dir, mask_name)
    })

print("="*60)
print(f"SAM2 Training Data Preparation - Epidural Hemorrhage Dataset")
print("="*60)
print(f"Configuration:")
print(f"  Points per object: {POINTS_PER_OBJECT}")
print(f"  Training samples: {len(train_data)}")
print(f"  Validation samples: {len(val_data)}")
print("="*60)

# Process and save visualizations for a few samples
num_samples_to_visualize = min(5, len(train_data))

print(f"\nGenerating {num_samples_to_visualize} visualizations...")

total_points = 0
for i in range(num_samples_to_visualize):
    sample = train_data[i]
    image_name = os.path.basename(sample["image"]).split('.')[0]
    save_path = os.path.join(visualization_dir, f"train_viz_{image_name}.png")
    
    img, binary_mask, points, num_masks = read_batch(
        sample["image"], 
        sample["annotation"], 
        num_points_per_object=POINTS_PER_OBJECT,
        save_visualization=True,
        save_path=save_path
    )
    
    total_points += len(points)
    print(f"  [{i+1}/{num_samples_to_visualize}] {image_name}:")
    print(f"      Objects: {num_masks} | Points: {len(points)} | Saved: {save_path}")

print(f"\n✓ All visualizations saved to: {visualization_dir}")
print(f"\nAverage points per sample: {total_points / num_samples_to_visualize:.1f}")
print(f"\nData shapes (first sample):")
print(f"  Image: {img.shape}")
print(f"  Binary mask: {binary_mask.shape}")
print(f"  Points: {points.shape}")
print("\n" + "="*60)
print("Ready for SAM2 training!")
print("="*60)




sam2_checkpoint = "sam2_hiera_small.pt"  # @param ["sam2_hiera_tiny.pt", "sam2_hiera_small.pt", "sam2_hiera_base_plus.pt", "sam2_hiera_large.pt"]
model_cfg = "sam2_hiera_s.yaml" # @param ["sam2_hiera_t.yaml", "sam2_hiera_s.yaml", "sam2_hiera_b+.yaml", "sam2_hiera_l.yaml"]

sam2_model = build_sam2(model_cfg, sam2_checkpoint, device="cuda")
predictor = SAM2ImagePredictor(sam2_model)




# Train mask decoder.
predictor.model.sam_mask_decoder.train(True)

# Train prompt encoder.
predictor.model.sam_prompt_encoder.train(True)

# Configure optimizer.
optimizer=torch.optim.AdamW(params=predictor.model.parameters(),lr=0.0001,weight_decay=1e-4) #1e-5, weight_decay = 4e-5

# Mix precision.
scaler = torch.cuda.amp.GradScaler()

# No. of steps to train the model.
NO_OF_STEPS = 3000 # @param 

# Fine-tuned model name.
FINE_TUNED_MODEL_NAME = "fine_tuned_sam2"

accumulation_steps = 4



# Initialize scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.2)

# Mixed precision scaler (updated for newer PyTorch)
scaler = torch.amp.GradScaler('cuda')

print("\nStarting training...\n")

# Training loop
mean_iou = 0
for step in range(1, NO_OF_STEPS + 1):
    # Randomly select a training sample
    sample_idx = np.random.randint(0, len(train_data))
    sample = train_data[sample_idx]
    
    try:
        # Read batch - FIXED FUNCTION CALL
        image, mask, input_point, num_masks = read_batch(
            sample["image"],
            sample["annotation"],
            num_points_per_object=POINTS_PER_OBJECT,
            save_visualization=False
        )
        
        # Skip if no valid masks or points
        if num_masks == 0 or len(input_point) == 0:
            continue
        
        # Create labels (all positive points)
        input_label = np.ones((input_point.shape[0], 1))
        
        with torch.amp.autocast('cuda'):  # Updated for newer PyTorch
            # Set image
            predictor.set_image(image)
            
            # Prepare prompts
            mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
                input_point, input_label, box=None, mask_logits=None, normalize_coords=True
            )
            
            if unnorm_coords is None or labels is None or unnorm_coords.shape[0] == 0:
                continue
            
            # Get embeddings
            sparse_embeddings, dense_embeddings = predictor.model.sam_prompt_encoder(
                points=(unnorm_coords, labels), boxes=None, masks=None
            )
            
            # Decode masks
            batched_mode = unnorm_coords.shape[0] > 1
            high_res_features = [
                feat_level[-1].unsqueeze(0) 
                for feat_level in predictor._features["high_res_feats"]
            ]
            
            low_res_masks, prd_scores, _, _ = predictor.model.sam_mask_decoder(
                image_embeddings=predictor._features["image_embed"][-1].unsqueeze(0),
                image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=batched_mode,
                high_res_features=high_res_features,
            )
            
            # Post-process masks
            prd_masks = predictor._transforms.postprocess_masks(
                low_res_masks, predictor._orig_hw[-1]
            )
            
            # Calculate loss
            gt_mask = torch.tensor(mask.astype(np.float32)).cuda()
            prd_mask = torch.sigmoid(prd_masks[:, 0])
            
            # Segmentation loss (Binary Cross Entropy)
            seg_loss = (
                -gt_mask * torch.log(prd_mask + 1e-7) - 
                (1 - gt_mask) * torch.log((1 - prd_mask) + 1e-7)
            ).mean()
            
            # IoU calculation
            inter = (gt_mask * (prd_mask > 0.5)).sum(1).sum(1)
            iou = inter / (
                gt_mask.sum(1).sum(1) + 
                (prd_mask > 0.5).sum(1).sum(1) - 
                inter + 1e-7
            )
            
            # Score loss
            score_loss = torch.abs(prd_scores[:, 0] - iou).mean()
            
            # Total loss
            loss = seg_loss + score_loss * 0.05
            
            # Gradient accumulation
            loss = loss / accumulation_steps
            scaler.scale(loss).backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(predictor.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            if step % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                predictor.model.zero_grad()
            
            # Update scheduler
            scheduler.step()
            
            # Update running IoU
            mean_iou = mean_iou * 0.99 + 0.01 * np.mean(iou.cpu().detach().numpy())
            
            # Log progress
            if step % 100 == 0:
                print(f"Step {step:4d}/{NO_OF_STEPS} | IoU: {mean_iou:.4f} | "
                      f"Loss: {loss.item() * accumulation_steps:.4f}")
            
            # Save checkpoint
            if step % 500 == 0:
                checkpoint_name = f"{FINE_TUNED_MODEL_NAME}_step_{step}.pth"
                torch.save(predictor.model.state_dict(), checkpoint_name)
                print(f"✓ Checkpoint saved: {checkpoint_name}")
    
    except Exception as e:
        print(f"Error at step {step}: {str(e)}")
        continue

# Save final model
final_checkpoint = f"{FINE_TUNED_MODEL_NAME}_final.pth"
torch.save(predictor.model.state_dict(), final_checkpoint)
print("\n" + "=" * 60)
print(f"Training completed! Final model saved: {final_checkpoint}")
print(f"Final IoU: {mean_iou:.4f}")
print("=" * 60)































