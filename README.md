# Sri Lankan Food Classifier

A convolutional neural network that recognises **22 traditional Sri Lankan foods and sweets** from a photo, served through a small Flask web app. The dataset was collected and labelled by hand, backgrounds were removed with segmentation models, and the images were normalised to 100 x 100 before training.

![One sample from each of the 22 classes](samples/_class_grid.png)

## Why this project

Sri Lankan traditional foods such as kavum, kiribath and pittu have no public image dataset, so this project builds one from scratch and trains a classifier on it. The end-to-end pipeline covers data collection, cleaning, augmentation, model training and a deployable web interface.

## Pipeline

1. **Collection.** Photos of 22 food types were gathered, many taken on a phone.
2. **Background removal.** Grounding DINO + Segment Anything 2 isolate the food item and drop the background (`preprocessing_background_removal.ipynb`), so the model learns the food and not the plate or table.
3. **Normalisation and augmentation.** Images resized to 100 x 100 RGB. Flips, rotation, zoom and contrast augmentation expand the set to 8,286 images.
4. **Split.** 80 / 20 train / test (6,619 / 1,667 images), with a validation slice taken from the training set.
5. **Training.** A custom CNN (five Conv2D + MaxPooling blocks, 32 to 128 filters, dense head, RMSprop, 32 epochs) and, for comparison, a MobileNet transfer-learning model with a frozen ImageNet backbone.
6. **Deployment.** `app.py` loads the trained custom CNN and serves an upload form at `localhost:5000` that returns the predicted class and confidence.

## Results

| Model | Validation accuracy (final epoch) |
|---|---|
| **Custom CNN (deployed)** | **99.8 %** |
| MobileNet (frozen backbone) | 97.6 % |

Training and validation curves track each other closely, with no sign of overfitting. The custom CNN was chosen for deployment: it is 1.2 MB, needs no pretrained weights and runs in real time on CPU.

Because the dataset is augmented from a smaller set of originals, images of the same dish can appear in both splits in different transformations, so these numbers are optimistic for photos taken under new conditions. Next steps are a strictly per-original split and more source photos per class.

## Classes

Alavade, Aluva, Bada Irugu, Cutlet, Haalpiti aluwa, Itli, Kavum, Kiri appa, Kiribath, Kithul thalapa, Konda kewum, Levariya, Mun kewum, Munguli, Panivalalu, Pittu, Roll, Roti, Thala aggala, Unduvade, Valithalapa, Wandu.

## Repository layout

```
food_classification_cnn.ipynb            data pipeline, EDA, CNN and MobileNet training, predictions
preprocessing_background_removal.ipynb   Grounding DINO + SAM 2 background removal and 100x100 resize
app.py                                   Flask inference app
model/new_final_model.h5                 trained custom CNN (1.2 MB)
templates/                               upload and result pages
samples/                                 one image per class
```

## Running the web app

```
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`, upload a food photo, and the page returns the predicted class with its confidence.

## Dataset

The image set (about 8,000 files) is not tracked in this repository. It is available on request. To retrain, place the class folders under `100x100/<class_name>/` and run `food_classification_cnn.ipynb`.

## Tech stack

Python, TensorFlow / Keras, Flask, Pillow, NumPy, Matplotlib, Grounding DINO, Segment Anything 2.

## Author

Kavindu Sachintha, BSc (Hons) Data Science. March 2025.

## License

MIT
