# 🎨 Anime Character Generation using GAN

A simple Deep Convolutional GAN (DCGAN) in PyTorch that learns from 10,000 anime faces and generates new ones. It also counts how many fake images were **caught** by the Discriminator and how many **fooled** it in every epoch.

## 📌 How It Works

Two neural networks compete with each other:

- **Generator (G), the counterfeiter:** turns 100 random numbers (noise) into a fake anime face. It never sees the real images.
- **Discriminator (D), the police:** looks at an image and gives a score from 0 (fake) to 1 (real).

D learns to separate real images from fake ones, while G uses D's feedback to make more realistic faces.

## 📂 Dataset

- **Source:** [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset) on Kaggle (about 63,000 images)
- **Used for training:** 10,000 randomly selected images
- **Preprocessing:** resized to 64×64, converted to tensors, normalized to the range -1 to 1
- Downloaded inside the notebook with `kagglehub`

## ⚙️ Settings

| Setting | Value |
|---|---|
| Image size | 64 × 64 (RGB) |
| Batch size | 64 |
| Noise size | 100 |
| Epochs | 15 |
| Learning rate | 0.0002 |
| Optimizer | Adam (beta1 = 0.5) |
| Loss | Binary Cross Entropy (BCELoss) |
| Device | CPU |

## 🏗️ Model Architecture

**Generator (inverse CNN)**

`Noise (100) → 4×4 → 8×8 → 16×16 → 32×32 → 64×64 RGB image`

Uses `ConvTranspose2d`, `BatchNorm2d` and `ReLU`, with `Tanh` at the output.

**Discriminator (CNN binary classifier)**

`64×64 RGB image → 32×32 → 16×16 → 8×8 → 4×4 → 1 score`

Uses `Conv2d`, `BatchNorm2d` and `LeakyReLU`, with `Sigmoid` at the output.

## 📝 Notebook Steps

1. Load the libraries
2. Choose the settings
3. Download the dataset
4. Prepare the images
5. Build the Generator
6. Build the Discriminator
7. Define the loss and optimizers
8. Train the GAN and count caught and fooled images
9. Show the results table
10. Plot the graphs (caught vs fooled, and loss)
11. Compare the generated images from epochs 1, 7 and 15
12. Save the trained Generator

## 📊 Results

Training took about 27 minutes on CPU in Google Colab.

| | Fake images | Share |
|---|---|---|
| Caught by D | 139,070 | 92.9% |
| Fooled D | 10,690 | 7.1% |
| **Total** | **149,760** | **100%** |

| Epoch | Caught | Fooled D | Fooled % | Real images recognized |
|---|---|---|---|---|
| 1 | 9,323 | 661 | 6.6% | 93.0% |
| 5 | 8,933 | 1,051 | 10.5% | 86.9% |
| 10 | 9,240 | 744 | 7.5% | 90.2% |
| 15 | 9,538 | 446 | 4.5% | 93.2% |

- The fooled percentage was highest in epoch 5 (10.5%) and ended at 4.5%.
- The Discriminator stayed the stronger network, because it kept learning too.
- The Generator's loss stayed around 5 and the Discriminator's around 0.4 to 0.5, with no sudden blow-up.
- The Generator's progress is judged from the images in Step 11, not from the loss.

## 🚀 How to Run

1. Open `Anime_GAN_Simple.ipynb` in [Google Colab](https://colab.research.google.com).
2. Click **Runtime → Run all**.
3. Wait about 30 minutes for training to finish.
4. The trained model downloads as `generator.pth`.

## 🔮 Future Improvements

- Train on more images and for more epochs
- Use a GPU for faster training
- Tune the training so the Generator and Discriminator are better balanced

## 🛠️ Tools Used

Python, PyTorch, Torchvision, Matplotlib, Pillow, KaggleHub, Google Colab
