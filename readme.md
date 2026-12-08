# CVI620 Final Project: Self-Driving Car

Steering angle prediction from front-camera images using the Nvidia CNN, tested in the Udacity simulator.

## Team

Group 9

Mark Kudriavtsev, 172269227

Tyler Yeh, 148354236

## Approach

### Data Collection and Creation

Data was collected in the simulator's "training mode" option using the left track. 5 laps were recorded driving forward around the track and 5 going reverse. The simulator recorded the images to an IMG folder and driving_log.csv with columns for centre, left, right, steering, throttle, brake and speed.

### Balancing the Dataset

data_loading.py is responsible for balancing the dataset. It plots the steering histogram and caps the samples per bin to 400 so that driving straight does not dominate the data.

### Data Augmentation
augmentation.py improves the generalization of the model, making the collected images diverse. Zoom, pan, rotation, change brightness and horizontal flip techniques were used. Each were applied randomly at a 50% probability to the training set data.

### Preprocessing

Before an image goes into the model it goes through the following steps: 

1. The top and bottom of the image are cropped (rows 60 to 135), since the sky and the hood of the car are not relevant for steering
2. The image is converted from RGB to YUV, to separate brightness from color
3. A 3x3 Gaussian blur is applied to reduce noise
4. The image is resized to 200x66, which is the input size of the model
5. Pixel values are normalized by dividing them by 255

The same function is used during training and in the simulator, so the model always sees images that were processed the same way.

![Preprocessing](plots/preprocessing.png)

### Batching the Dataset
a function that divides the dataset into batches of 32. It is used during the training to efficiently process the data and apply augmentation.

### Model

The model is based on the Nvidia PilotNet architecture. It has 5 convolutional layers, the first 3 use 5x5 filters with a stride of 2, and the last 2 use 3x3 filters with a stride of 1. After that the output is flattened and goes through 3 dense layers with 100, 50 and 10 neurons, and a final dense layer with 1 neuron that outputs the steering angle. All of the layers except the last one use the ELU activation. The model has around 252,000 parameters.

Since predicting the steering angle is a regression problem, the model uses mean squared error as the loss and the last layer has no activation. The optimizer is Adam with a learning rate of 0.0001. 

### Training

The training script loads recordings, smooths the steering angles, adds the left and right camera images, balances the data and splits it into 80% training and 20% validation. The model is trained for 25 epochs with 300 batches of 32 images per epoch. Since the training generator picks random images and augments them, the model sees a different version of the data every epoch.

For the final model we used 27,951 images, which becomes 5,073 after balancing.

### Evaluation

![Loss](plots/loss.png)

The training loss ended up at 0.038 and the validation loss at 0.019. Validation is lower because the validation images are not augmented, so they are easier. The two lines go down together, so there is no overfitting.

Loss numbers alone are not enough to evaluate a model. So each iteration of the model was tested in the simulator until it could adequately drive a full lap.

### Testing

The test script starts a server that the simulator connects to in autonomous mode. For every frame the simulator sends, the script decodes the image, preprocesses it, and asks the model for the steering angle. It then sends the steering angle and the throttle back to the simulator. The throttle is set based on the current speed, so the car speeds up to 10 mph and then holds that speed.

## Challenges

The first model that trained without errors drove fine on straight parts of the track, but on the first sharp turn it either turned too much or not enough and drove off the track. The loss values looked fine, so to find out what was wrong I had to log frames from the simulator together with the angle the model predicted, and look through them.

The first problem was the steering labels. The recording was made with the mouse, but in some turns the mouse was let go for a moment, so the steering angle would drop to 0 for a few frames in the middle of the turn. A lot of turn frames had these short zeros, which taught the model that going straight in a turn is in fact a great idea. This was fixed by smoothing the angles with an average over 7 frames, which filled in the gaps.

The second problem was that the car did not know how to get back to the center once it started drifting. All of the data was "perfect", meaning it was recorded while driving in the middle of the road, so the model never saw what it looks like to be near the edge. When the car touched the yellow line it would either do nothing or turn hard the wrong way. I tried a few things in order to fix this:

- The pan augmentation moved the image sideways but kept the same steering angle, which teaches the model the wrong thing. I changed it so the angle is adjusted by how far the image was moved.
- I recorded a few recovery clips, where I drove to the edge of the road and only recorded the part where I steer back to the center.
- I lowered the number of images per bin when balancing from 1000 to 400, so the straight driving images do not take over.

These helped, but the car still drifted off on some turns. What eventually fixed it was using the left and right camera images. The left and right cameras show what the road looks like when the car is a bit off center, which is what the model was missing. I added them to the training data with a steering correction of +0.2 for the left camera and -0.2 for the right camera, so the model learns to steer back to the middle.

When the model is actually driving, the simulator only sends the center image, so the model drives using only that.

## Setup

1. Install Python 3.9.

2. Install the packages:

```
pip install -r requirements.txt
```

3. Download the Udacity simulator (Term 1).

4. Put each recording in its own folder inside `data/`, with the `driving_log.csv` file and the `IMG` folder from the simulator, for example `data/real/driving_log.csv` and `data/real/IMG/`.

## Training

From the root of the repo, run the training script with the recording folders you want to use:

```
python src/main.py data/real data/recovery
```

This saves the model to `models/model.h5` and the loss plot to `plots/loss.png`.

## Testing

1. From the root of the repo, start the server:

```
python src/TestSimulation.py
```

2. Open the simulator, pick the first track and select Autonomous Mode.

3. The car will start driving on its own, and the steering angle, throttle and speed will be printed in the terminal.
