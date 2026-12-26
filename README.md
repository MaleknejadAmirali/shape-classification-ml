# Geometric Shape Classification

## Project Overview
This project uses Machine Learning to recognize six geometric shapes from small 16×16 images. It uses a generated dataset of hand-drawn style outlines and a Support Vector Machine (SVM).

## Dataset

The dataset was generated programmatically with `generate_dataset.py`, using NumPy and Pillow. It contains 600 grayscale PNG images with black outlines on a white background.

| Class | Images |
|---|---:|
| Circle | 100 |
| Square | 100 |
| Rectangle | 100 |
| Triangle | 100 |
| Ellipse | 100 |
| Star | 100 |
| **Total** | **600** |

The shapes vary in size, position, proportions and rotation.

## Technologies Used
- Python
- NumPy
- Pandas
- Pillow
- Scikit-learn
- Jupyter Notebook

## Project Workflow
1. Load the images
2. Convert each image into 256 binary values (1 = black, 0 = white)
3. Explore the data
4. Split data into training and testing sets (stratified 80/20)
5. Train an SVM with an RBF kernel
6. Evaluate model performance
7. Predict the shape in a new drawing

## Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 82.5% |
| Macro F1 Score | 0.827 |
| Cross-Validation Accuracy | 72.9% |

The model correctly classified 99 of the 120 test images.

| Shape | Recall |
|---|---:|
| Star | 100% |
| Square | 95% |
| Triangle | 90% |
| Rectangle | 75% |
| Circle | 70% |
| Ellipse | 65% |

## Project Structure

```text
shape-classification/
│
├── data/
│   ├── circle/
│   ├── square/
│   ├── rectangle/
│   ├── triangle/
│   ├── ellipse/
│   ├── star/
│   ├── labels.csv
│   └── README.txt
│
├── shapes_to_pandas.ipynb
├── generate_dataset.py
├── sample_square.png
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/MaleknejadAmirali/shape-classification.git
   cd shape-classification
   ```

2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Open the notebook:

   ```bash
   jupyter notebook shapes_to_pandas.ipynb
   ```

4. Run all cells. To test your own drawing, change `sample_square.png` in the last cell to your file name.

## Model
The project uses a **Support Vector Machine** with an RBF kernel (`C=10`, `gamma=0.05`). These settings were selected using 5-fold cross-validation on the training set.

## Conclusion

This project demonstrates an end-to-end image classification workflow, from dataset generation to prediction on new drawings.

The model achieved 82.5% accuracy on the test set. Stars, squares and triangles were recognized best, while ellipses were the most difficult.

Through this project, I gained practical experience in dataset generation, image preprocessing, model training and evaluating classification models.

## Future Improvements

- Add more training images and data augmentation.
- Center and scale shapes consistently before training.
- Experiment with a Convolutional Neural Network (CNN).
- Test the model on a set of real hand-drawn shapes.

## Author
Amirali Maleknejad