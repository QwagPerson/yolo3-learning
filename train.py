import torch
import torch.optim as optim
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from lib import YOLOv3, YOLOLoss, Dataset, ANCHORS, save_checkpoint, IMAGE_SIZE, S


# Define the train function to train the model
def training_loop(loader, model, optimizer, loss_fn, scaler, scaled_anchors, device):
    # Creating a progress bar
    progress_bar = tqdm(loader, leave=True)

    # Initializing a list to store the losses
    losses = []
	
    # Iterating over the training data
    for _, (x, y) in enumerate(progress_bar):
        x = x.to(device)
        y0, y1, y2 = (
            y[0].to(device),
            y[1].to(device),
            y[2].to(device),
        )

        with torch.cuda.amp.autocast():
            # Getting the model predictions
            outputs = model(x)
            # Calculating the loss at each scale
            loss = (
                  loss_fn(outputs[0], y0, scaled_anchors[0])
                + loss_fn(outputs[1], y1, scaled_anchors[1])
                + loss_fn(outputs[2], y2, scaled_anchors[2])
            )

        # Add the loss to the list
        losses.append(loss.item())

        # Reset gradients
        optimizer.zero_grad()

        # Backpropagate the loss
        scaler.scale(loss).backward()

        # Optimization step
        scaler.step(optimizer)

        # Update the scaler for next iteration
        scaler.update()

        # update progress bar with loss
        mean_loss = sum(losses) / len(losses)
        progress_bar.set_postfix(loss=mean_loss)


# Transform for training
train_transform = A.Compose(
    [
        # Rescale an image so that maximum side is equal to image_size
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        # Pad remaining areas with zeros
        A.PadIfNeeded(
            min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT
        ),
        # Random color jittering
        A.ColorJitter(
            brightness=0.5, contrast=0.5,
            saturation=0.5, hue=0.5, p=0.5
        ),
        # Flip the image horizontally
        A.HorizontalFlip(p=0.5),
        # Normalize the image
        A.Normalize(
            mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255
        ),
        # Convert the image to PyTorch tensor
        ToTensorV2()
    ], 
    # Augmentation for bounding boxes
    bbox_params=A.BboxParams(
                    format="yolo", 
                    min_visibility=0.4, 
                    label_fields=[]
                )
)

if __name__ == "__main__":

    device = 'cpu' if not torch.cuda.is_available() else 'cuda'
    leanring_rate = 1e-4
    batch_size = 32
    epochs = 80
    save_model = True

    # Creating the model from YOLOv3 class
    model = YOLOv3().to(device)

    # Defining the optimizer
    optimizer = optim.Adam(model.parameters(), lr = leanring_rate)

    # Defining the loss function
    loss_fn = YOLOLoss()

    # Defining the scaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler()

    # Defining the train dataset
    train_dataset = Dataset(
        image_dir="D:\\Data\\pascal\\VOC2012_train_val\\VOC2012_train_val\\JPEGImages",
        label_dir="D:\\Data\\pascal\\VOC2012_train_val\\VOC2012_train_val\\Annotations",
        grid_sizes=[13, 26, 52],
        anchors=ANCHORS,
        transform=train_transform
    )

    # Defining the train data loader
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size = batch_size,
        num_workers = 8,
        shuffle = True,
        pin_memory = True,
    )

    # Scaling the anchors
    scaled_anchors = (
        torch.tensor(ANCHORS) * 
        torch.tensor(S).unsqueeze(1).unsqueeze(1).repeat(1,3,2)
    ).to(device)

    # Training the model
    for e in range(1, epochs+1):
        print("Epoch:", e)
        training_loop(train_loader, model, optimizer, loss_fn, scaler, scaled_anchors, device=device)

        # Saving the model
        if save_model:
            save_checkpoint(model, optimizer, filename=f"checkpoint.pth.tar")


