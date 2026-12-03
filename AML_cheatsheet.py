
python -m pip install numpy pandas scikit-learn matplotlib pillow openpyxl



# ============ AML LAB CHEAT SHEET (Labs 01-12) ============
# Labs 08, 09, 11 need AML_Practice_Data.xlsx in the same folder.
# Run one lab at a time: copy a section into its own script.

# ---------- LAB 01: Functions & lists ----------
def warm_readings(values):                      # function takes a list
    warm = []                                   # empty result list
    for v in values:                            # loop over readings
        if v >= 30:                             # keep 30 or higher
            warm.append(v)                      # add to result
    return warm                                 # return new list

r = warm_readings([24, 31, 29, 35, 30])         # call function
print(r, len(r))                                # -> [31, 35, 30] 3


# ---------- LAB 02: pandas filtering ----------
import pandas as pd                             # pandas for tables

marks = pd.DataFrame({"Name": ["Ali", "Sara", "Bilal", "Noor"],
                      "Mark": [48, 75, 50, 87]})  # make DataFrame
passed = marks[marks["Mark"] >= 50]             # rows with mark >= 50
print(passed["Name"].tolist())                  # -> ['Sara', 'Bilal', 'Noor']
print(round(passed["Mark"].mean(), 1))          # -> 70.7


# ---------- LAB 03: Linear regression ----------
from sklearn.linear_model import LinearRegression

current = [[1], [2], [3], [4]]                  # input (2D)
power = [12, 24, 36, 48]                        # target
model = LinearRegression().fit(current, power)  # train
print(f"{model.predict([[5]])[0]:.1f} W")       # -> 60.0 W


# ---------- LAB 04: KNN ----------
from sklearn.neighbors import KNeighborsClassifier

readings = [[1], [2], [3], [7], [8], [9]]       # vibration data
labels = ["normal"] * 3 + ["high"] * 3          # class labels
knn = KNeighborsClassifier(n_neighbors=3)       # k = 3
knn.fit(readings, labels)                       # train
print(knn.predict([[2.5], [7.5]]).tolist())     # -> ['normal', 'high']


# ---------- LAB 05: Neural net forward pass ----------
import numpy as np

x = np.array([1, 2])                            # input
W = np.array([[1, -1], [0, 2]])                 # hidden weights
hidden = np.maximum(0, W @ x)                   # matrix multiply + ReLU
out = hidden.sum() - 1                          # output neuron
print(hidden.tolist(), out)                     # -> [0, 4] 3


# ---------- LAB 06: Max pooling ----------
image = np.array([[1, 5, 2, 3], [4, 0, 7, 1],
                  [2, 8, 1, 0], [3, 6, 4, 9]])  # 4x4 image
pooled = np.zeros((2, 2), dtype=int)            # 2x2 output
for r in range(2):                              # block row
    for c in range(2):                          # block column
        block = image[2*r:2*r+2, 2*c:2*c+2]     # 2x2 block
        pooled[r, c] = block.max()              # max of block
print(pooled)                                   # -> [[5 7] [8 9]]


# ---------- LAB 07: Resize & flip image ----------
from matplotlib.cbook import get_sample_data
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

path = get_sample_data("grace_hopper.jpg", asfileobj=False)  # file path
with Image.open(path) as photo:                 # open with Pillow
    resized = photo.convert("RGB").resize((160, 200))  # width x height
flipped = ImageOps.mirror(resized)              # horizontal flip

fig, axes = plt.subplots(1, 2)                  # two side-by-side plots
for ax, img, t in zip(axes, [resized, flipped], ["Resized", "Flipped"]):
    ax.imshow(img)                              # show image
    ax.set_title(t)                             # title
    ax.axis("off")                              # hide axes
plt.show()


# ---------- LAB 08: LSTM cell ----------
import math

data = pd.read_excel("AML_Practice_Data.xlsx", sheet_name="DailyCases")

def sigmoid(v):                                 # sigma(v)
    return 1 / (1 + math.exp(-v))

c = h = 0.0                                     # start states
for row in data.itertuples():                   # each day
    x = row.Cases / 20                          # scale input
    s = x + h                                   # input + prev hidden
    f, i, o = sigmoid(s), sigmoid(-s), sigmoid(x)  # gates
    c = f * c + i * math.tanh(s)                # new cell state
    h = o * math.tanh(c)                        # new hidden state
    print(row.Day, f"{c:.3f}", f"{h:.3f}")      # -> 1 0.174 0.108 ...


# ---------- LAB 09: GAN loss plot ----------
log = pd.read_excel("AML_Practice_Data.xlsx", sheet_name="GANLog")

plt.plot(log["Epoch"], log["GeneratorLoss"], "o-", label="Generator")
plt.plot(log["Epoch"], log["DiscriminatorLoss"], "s-", label="Discriminator")
plt.xlabel("Epoch")                             # x label
plt.ylabel("Loss")                              # y label
plt.xticks(log["Epoch"])                        # whole epochs
plt.legend()                                    # legend
plt.show()
# Answer: generator loss decreases (1.60 -> 0.74)


# ---------- LAB 10: Reconstruction error ----------
actual = np.array([[2, 3, 4], [5, 5, 5], [8, 9, 10]])
rebuilt = np.array([[2, 3, 4], [4, 5, 6], [5, 6, 7]])
errors = np.abs(actual - rebuilt).mean(axis=1)  # MAE per window
print([f"{e:.2f}" for e in errors])             # -> ['0.00','0.67','3.00']
print((np.where(errors > 1.0)[0] + 1).tolist()) # -> [3]


# ---------- LAB 11: Sentiment accuracy ----------
from sklearn.metrics import accuracy_score

reviews = pd.read_excel("AML_Practice_Data.xlsx", sheet_name="Reviews")
actual = reviews["Actual"]                      # true labels
predicted = reviews["Predicted"]                # model labels
print(f"Accuracy: {accuracy_score(actual, predicted):.1%}")  # -> 83.3%
for row in reviews[actual != predicted].itertuples():        # wrong ones
    print(row.Review, row.Actual, row.Predicted, sep=" | ")


# ---------- LAB 12: Filter YOLO detections ----------
detections = [("car", 0.85, (10, 20, 50, 60)),
              ("person", 0.49, (5, 5, 15, 45)),
              ("bike", 0.50, (30, 10, 55, 30))]  # (class, conf, box)
for label, score, (l, t, r, b) in detections:   # unpack each
    if score >= 0.50:                           # keep confident ones
        print(label, r - l, b - t)              # -> car 40 40 / bike 25 20
