# CVI620 Final Project: Self-Driving Car

Steering angle prediction from front-camera images using the Nvidia CNN, tested in the Udacity simulator.

## Team
Group 9

Tyler Yeh, 148354236

## Approach

### Data Collection and Creation
Data was collected in the simulator's "training mode" option using the left track. 5 laps were recorded driving forward around the track and 5 going reverse. The simulator recorded the images to an IMG folder and driving_log.csv with columns for centre, left, right, steering, throttle, brake and speed. For this project, only the centre image and steering value are used.

### Balancing the Dataset
data_loading.py is responsible for balancing the dataset. It plots the steering histogram and caps the sample per bin to 1000 samples per bin so that driving straight does not dominate the data.

### Data Augmentation
augmentation.py improves the generalization of the model, making the collected images diverse. Zoom, pan, rotation, change brightness and horizontal flip techniques were used. Each were applied randomly at a 50% probability to the training set data.

### Batching the Dataset
a function that divides the dataset into batches of 64. It is used during the training to efficiently process the data and apply augmentation.

## Challenges

## Setup

## Training

## Testing
