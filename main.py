#COSC 3P96 Project | 7484983 | la21vp
#I had to use Python 3.11 to import tensorflow and numpy, likely have to do this as well if running yourself!
#To download the numpy I had to use pip install "numpy<2.0" to get around restrictions for getting the initial celeb_a files, this may be a problem for you as well.
#To download the Celeb_A dataset I used the official website (https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)'s Google Drive link (see: "please download the dataset using Google Drive")

#For CNN
import tensorflow as tf
#For visualization
import matplotlib.pyplot as plt
#For math and arrays, but also a lot of stuff generally
import numpy as np
#Showing images
from PIL import Image
import os
#Importing custom files
from tkinter import filedialog
import tkinter as tk

#Seed the randoms to my student number again
np.random.seed(7484983)


#Calculates evaluation metrics precision, recall and f1 score
def calculate_f1(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == -1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == -1))

    #For each, we make sure the denominator is greater than 0 to make sure no division by zero
    #Calculate precision
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0.0

    #Calculate recall
    if (tp + fn) > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0.0

    #Calculate f1 score
    if (precision + recall) > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


#Our activation function is if output > 0, we predict the given class
def perceptron_predict(x, weights, bias):
    #Get the output of the linear equation for each x in an array
    linear_output = np.dot(x, weights) + bias
    predictions = np.where(linear_output > 0, 1, -1)
    #Return the array of predictions for each x
    return predictions


#Train the single perceptron
def train_perceptron(x, y, epochs, lr):
    #Will be 3990 (57*70)
    n_samples, n_features = x.shape

    #Initialize weights to small random values and bias to zero
    weights = np.random.randn(n_features) * 0.01
    bias = 0

    #Keep track of the history of evaluation metrics for graphing
    history = {'epoch': [], 'precision': [], 'recall': [], 'f1': []}

    #Interative for each epoch
    for epoch in range(epochs):
        errors = 0

        #Randomly shuffle the training data for each epoch so there are no big dead zones of no sneakers
        indices = np.random.permutation(n_samples)
        x_shuffled = x[indices]
        y_shuffled = y[indices]

        #For each of the training data items
        for i in range(n_samples):
            #Calculate the current linear equation
            linear_output = np.dot(x_shuffled[i], weights) + bias
            #Activation function deciding whether to classify sneaker or not
            prediction = 1 if linear_output > 0 else -1

            #If the prediction was wrong, update weight and bias considering learning rate
            if prediction != y_shuffled[i]:
                weights += lr * y_shuffled[i] * x_shuffled[i]
                bias += lr * y_shuffled[i]
                #Increment error so we know how many errors this epoch
                errors += 1

            #Print our evaluation metrics every 30000 samples
            if (i + 1) % 30000 == 0:
                all_predictions = perceptron_predict(x, weights, bias)
                precision, recall, f1 = calculate_f1(y, all_predictions)
                print(f"  Epoch {epoch + 1}, Sample {i + 1}: P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}")

        #Get evaluation metrics on full training set after each epoch
        all_predictions = perceptron_predict(x, weights, bias)
        precision, recall, f1 = calculate_f1(y, all_predictions)
        history['epoch'].append(epoch + 1)
        history['precision'].append(precision)
        history['recall'].append(recall)
        history['f1'].append(f1)

        print(
            f"Epoch {epoch + 1}: "
            f"Precision = {precision:.4f}, "
            f"Recall = {recall:.4f}, "
            f"F1 = {f1:.4f} | "
            f"Predictions: 1's={np.sum(all_predictions == 1)}, "
            f"-1's={np.sum(all_predictions == -1)}, "
            f"Errors = {errors}"
        )

        #Stop early if perfectly classified (our stopping mechanism is either perfect classification (with 60,000 very doubtful) or reaching maximum epochs
        if errors == 0:
            print(f"Converged at epoch {epoch + 1}")
            break

    #Return the weights and bias and the history of all epochs
    return weights, bias, history


#Get evaluation metrics by predicting all test data
def evaluate_test(testX, testy, weights, bias):
    test_pred = perceptron_predict(testX, weights, bias)
    precision, recall, f1 = calculate_f1(testy, test_pred)
    print(f"\n=== Test Set Results ===")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"Predictions: 1's={np.sum(test_pred == 1)}, -1's={np.sum(test_pred == -1)}")
    return precision, recall, f1


#Plot the history of the perceptron to show improvement
def plot_history(history, title, filename):
    epochs = history['epoch']

    plt.figure(figsize=(12, 5))

    if 'f1' in history:
        #Perceptron plot: Just precision, recall and f1 score
        plt.plot(epochs, history['precision'], label='Precision', marker='o')
        plt.plot(epochs, history['recall'], label='Recall', marker='s')
        plt.plot(epochs, history['f1'], label='F1 Score', marker='^')
        plt.ylabel('Score')
        plt.legend()
    else:
        #MLP: plot loss and accuracy on separate axes
        ax1 = plt.gca()
        ax2 = ax1.twinx()

        ax1.plot(epochs, history['train_loss'], label='Train Loss', color='tab:blue', marker='o')
        ax1.plot(epochs, history['val_loss'], label='Val Loss', color='tab:orange', marker='s')
        ax2.plot(epochs, history['train_acc'], label='Train Accuracy', color='tab:green', marker='^', linestyle='--')
        ax2.plot(epochs, history['val_acc'], label='Val Accuracy', color='tab:red', marker='v', linestyle='--')

        ax1.set_ylabel('Loss')
        ax2.set_ylabel('Accuracy')

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    #For both graphs, x-axis is epochs
    plt.xlabel('Epoch')
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Plot saved to {filename}")


#3 Different kinds of Activation Functions
#Sigmoid
def sigmoid(z):
    #Clip to avoid overflow in exponent
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_derivative(a):
    return a * (1 - a)


#Tanh
def tanh(z):
    return np.tanh(z)


def tanh_derivative(a):
    return 1 - a ** 2


#ReLU
def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


#Softmax is used for multi-class classification tasks, but can also be used the same for single classification
def softmax(z):
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


#Initialize the three used activation functions as a dict
ACTIVATIONS = {'sigmoid': (sigmoid, sigmoid_derivative), 'tanh': (tanh, tanh_derivative), 'relu': (relu, relu_derivative)}


#Initialize the weights using some random small number initially
def initialise_weights(layer_sizes):
    #params keeps track of the weights and biases for each perceptron in the layer
    params = []
    for i in range(len(layer_sizes) - 1):
        params.append({
            'W': np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * 0.01,
            'b': np.zeros((1, layer_sizes[i + 1]))
        })
    return params


#Forward propagation, runs a full forward pass, returns a list of dicts per layer containing the inputs and weighted sum
def forward_pass(x, params, activation):
    #Get the activation function and create a list cache that keeps track of activation function output (a) and the weighted sum (z)
    activation_function, _ = ACTIVATIONS[activation]
    cache = []
    a = x

    #For each layer's weights and biases
    for i, layer in enumerate(params):
        #Get the weighted sum which allows us to shrink the number of perceptrons for the next hidden layer
        z = np.dot(a, layer['W']) + layer['b']

        #If the layer is the last, then perform softmax and get the classification prediction
        if i == len(params) - 1:
            a = softmax(z)
        #If not output layer, get the activtion function's output
        else:
            a = activation_function(z)

        #Append the cache with the new result
        cache.append({'z': z, 'a': a})

    #After all current perceptrons have been evaluated, return the cache with all a's and z's
    return cache


#Calculate Cross-Entropy Log Loss using the prediction and true value (onehot-ed)
def cross_entropy_loss(y_pred, y_true_onehot):
    #Get size
    n = y_pred.shape[0]
    #Limit predictions to avoid log(0)
    y_pred_limited = np.clip(y_pred, 1e-15, 1 - 1e-15)
    #Return loss as the cross entropy log loss
    loss = -np.sum(y_true_onehot * np.log(y_pred_limited)) / n
    return loss


#Backpropagation
def backward_pass(x, y_true_onehot, params, cache, activation):
    #Get the derivative of the activation function
    _, act_derivative = ACTIVATIONS[activation]

    #Set up parameters
    n = x.shape[0]
    n_layers = len(params)
    grads = [None] * n_layers

    #Get the difference between the confidence of the outer layer guess to the actual class to know how far off
    #(positive or negative) the confidence was
    delta = cache[-1]['a'] - y_true_onehot

    #Go backwards in layers until we reach the input layer
    for i in reversed(range(n_layers)):
        #Activation function output from previous layer (or raw input if first layer)
        a_prev = cache[i - 1]['a'] if i > 0 else x

        #Gradient for weights
        dW = np.dot(a_prev.T, delta) / n
        #Gradient for bias
        db = np.sum(delta, axis=0, keepdims=True) / n

        #Put both into gradient list
        grads[i] = {'dW': dW, 'db': db}

        #If not on the first layer
        if i > 0:
            #Propagate delta back through the activation derivative (Chain Rule)
            #ReLU derivative uses pre-activation z while sigmoid/tanh use output a
            if activation == 'relu':
                act_grad = act_derivative(cache[i - 1]['z'])
            else:
                act_grad = act_derivative(cache[i - 1]['a'])

            #Pass the error through the weight matrix scaled by the activation function's derivative
            delta = np.dot(delta, params[i]['W'].T) * act_grad

    #Return the list of gradients
    return grads


#Gradient Descent weight and bias update
def update_params(params, grads, lr):
    for i in range(len(params)):
        params[i]['W'] -= lr * grads[i]['dW']
        params[i]['b'] -= lr * grads[i]['db']
    return params


#Compute accuracy
def compute_accuracy(x, y_true_onehot, params, activation):
    #Call the forward pass through all inputs, get the output layer activation function outputs for our predictions
    cache = forward_pass(x, params, activation)
    y_pred = cache[-1]['a']

    #Get the max value in our prediction confidence list to get what our model supposes the right classification is
    predicted_classes = np.argmax(y_pred, axis=1)
    #Get what the actual class was
    true_classes = np.argmax(y_true_onehot, axis=1)

    #Compare the number of correct guesses of class between the model and real data
    return np.mean(predicted_classes == true_classes)


#Train the Multi-Layer Perceptron (MLP)
def train_mlp(trainX, trainy_oh, valX, valy_oh, layer_sizes, activation, epochs, lr, batch_size):
    #Initialize the weights as small random values
    params = initialise_weights(layer_sizes)
    n = trainX.shape[0]

    #History keeps track of epoch number, training and validation loss and accuracy
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    print(f"\nMLP: Activation: {activation.upper()}, Architecture: {layer_sizes}")

    #For each epoch, shuffle the data so groupings of one class are not always seen
    for epoch in range(epochs):
        indices = np.random.permutation(n)
        x_shuf = trainX[indices]
        y_shuf = trainy_oh[indices]

        #The Network uses batched updates so it does not update (which would included forward passing) for every single
        #input, instead it will update after certain numbers of batch, for the example here, I used 100 as the batch size
        for start in range(0, n, batch_size):
            x_batch = x_shuf[start:start + batch_size]
            y_batch = y_shuf[start:start + batch_size]

            #Send the batch of images and current weight and bias (along with the specified activation function
            #and calculate for forward propagation
            cache = forward_pass(x_batch, params, activation)

            #Backward propagation uses the activation output and prediction from forward propagation to figure out where
            #the model need to improve
            grads = backward_pass(x_batch, y_batch, params, cache, activation)

            #Update the parameters based on the information received through backpropagation
            #grads keeps track of how much the parameter should be altered and in which direction
            params = update_params(params, grads, lr)

        #train and test on the full set of images (54,000 training, 6,000 validation)
        train_cache = forward_pass(trainX, params, activation)
        val_cache = forward_pass(valX, params, activation)

        #Get the loss and accuracy of the model
        train_loss = cross_entropy_loss(train_cache[-1]['a'], trainy_oh)
        val_loss = cross_entropy_loss(val_cache[-1]['a'], valy_oh)
        train_acc = compute_accuracy(trainX, trainy_oh, params, activation)
        val_acc = compute_accuracy(valX, valy_oh, params, activation)

        #And store all the metrics in history under the specific epoch
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        #Print out the metrics to console
        print(f"Epoch {epoch+1:3d}: "
              f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f} | "
              f"Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

    #After all epochs have been run, return the weights, bias and list of all metrics
    return params, history


#Part 0: Preprocessing
#Load the images for each partition
def load_split(split_id, max_images=None):
    #Get the filename and partition id if it belongs
    filenames = [fn for fn, pid in partitions.items() if pid == split_id]

    #Add a max images parameter in case I don't want to use 160,000+ images every run
    if max_images:
        filenames = filenames[:max_images]

    #Report every 5000 images that they are still being collected
    images, labels = [], []
    for i, fn in enumerate(filenames):
        if i % 5000 == 0:
            print(f"  Loading {i}/{len(filenames)}...")

        #Load and resize image
        img_path = os.path.join(CELEBA_IMG_DIR, fn)
        #Shrink the image to smaller size
        img = Image.open(img_path).resize((IMG_W, IMG_H))
        #Create image array for eahc image containing all the pixel values
        img_arr = np.array(img, dtype='float32') / 255.0

        #Smiling label: attr file uses +1/-1, convert to 0/1 for MLP/CNN
        label = 1 if rows[fn][SMILING_IDX] == 1 else 0

        #add the image to the total images array
        images.append(img_arr)
        #Also keep track of the y's as labels for if the image had a smiling person or not
        labels.append(label)

    return np.array(images), np.array(labels)


#Turn the images greyscale, so we don't deal in colour, unneeded since there is such a vareity of colour in dataset
def to_grey_flat(rgb):
    #Take the average of the three colour values
    grey = (rgb[..., 0] + rgb[..., 1] + rgb[..., 2]) / 3
    #Flatten the image since we only have one colour value
    return grey.reshape(grey.shape[0], -1)


#I used local files since the dataset is far too large for my Google Drive for Colab or in a project directory
CELEBA_IMG_DIR = r'C:\Users\2004l\Downloads\img_align_celeba\img_align_celeba'
CELEBA_ATTR_TXT = r'C:\Users\2004l\Downloads\list_attr_celeba.txt'
CELEBA_PART_TXT = r'C:\Users\2004l\Downloads\list_eval_partition.txt'

IMG_H = 70
IMG_W = 57
TEST_IMAGE = '003865.jpg'

#Parse the attribute file, giving the boolean check for each image's attributes
print("Parsing attribute file...")
with open(CELEBA_ATTR_TXT, 'r') as f:
    #Get the header (number of images and names of attributes)
    n_images = int(f.readline().strip())
    attribute_names = f.readline().strip().split()

    #Rows collects all the attributes as separate arrays whose indexes all line up ot the associated image
    rows = {}
    for line in f:
        parts = line.strip().split()
        filename = parts[0]
        #Make an array for each image
        attributes = np.array([int(x) for x in parts[1:]])
        rows[filename] = attributes

#I decided to use Smiling as the attribute due to its equal occurances in the dataset ~48%
SMILING_IDX = attribute_names.index('Sideburns')
print(f"Smiling attribute index: {SMILING_IDX}")

#Parse the partition file, it gives us the separation for what each image is used for 0 = train, 1 = validation, 2 = test
print("Parsing partition file...")
partitions = {}
with open(CELEBA_PART_TXT, 'r') as f:
    for line in f:
        #get the partition and add to a new list which associates index num to image num
        parts = line.strip().split()
        partitions[parts[0]] = int(parts[1])

#Create a cache file so that the whole preprocessing does not need to be done every time
CACHE_FILE = r'celeba_cache.npz'

#Check if cache file exists
if os.path.exists(CACHE_FILE):
    print("Loading from cache...")
    cache = np.load(CACHE_FILE)
    trainX_rgb, trainy = cache['trainX_rgb'], cache['trainy']
    valX_rgb, valy = cache['valX_rgb'], cache['valy']
    testX_rgb, testy = cache['testX_rgb'], cache['testy']
    print("Done!")
else:
    #If no cache, load each image
    print(f"No cache found, loading from {CELEBA_IMG_DIR}, this may take a while!!")
    print("Loading training data...")
    #ADD "max_images=..." here if you do nto want to go through the whole dataset cause it takes forever!!!
    trainX_rgb, trainy = load_split(0, max_images=50000)
    print("Loading validation data...")
    valX_rgb, valy = load_split(0, max_images=10000)
    print("Loading testing data...")
    testX_rgb, testy = load_split(0, max_images=10000)

    #And save cache for future
    print("Saving cache...")
    np.savez_compressed(CACHE_FILE,
                        trainX_rgb=trainX_rgb, trainy=trainy,
                        valX_rgb=valX_rgb, valy=valy,
                        testX_rgb=testX_rgb, testy=testy)
    print("Cache saved!")

#Print the shape of each partition
print(f"\nTrain : {trainX_rgb.shape}, labels: {trainy.shape}")
print(f"Val   : {valX_rgb.shape}, labels: {valy.shape}")
print(f"Test  : {testX_rgb.shape}, labels: {testy.shape}")

#Turn all the images into greyscale and flatten
trainX_flat = to_grey_flat(trainX_rgb)
valX_flat = to_grey_flat(valX_rgb)
testX_flat = to_grey_flat(testX_rgb)

#Should be "images in training", 3990
print(f"Flat  : {trainX_flat.shape}")

#Check that the class chosen is fair and appears ~50% of the time in the dataset ot justify choice
n_smiling = np.sum(trainy == 1)
print(f"\nClass balance (train): Smiling={n_smiling}, Not Smiling={len(trainy)-n_smiling}")
print(f"Smiling rate: {n_smiling/len(trainy)*100:.1f}%")

#Get binary labels for whether the image has a smiling person or not
trainy_binary = np.where(trainy == 1, 1, -1)
valy_binary = np.where(valy == 1, 1, -1)
testy_binary = np.where(testy == 1, 1, -1)


#One-Hot labels for smiling or not for MLP
def one_hot(y, n_classes=2):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh


trainy_oh = one_hot(trainy)
valy_oh = one_hot(valy)
testy_oh = one_hot(testy)

#CNN uses RGB directly which is why we can't do greyscale and flattening before saving to cache :(
trainX_cnn_fit = trainX_rgb
valX_cnn = valX_rgb
testX_cnn = testX_rgb
trainy_fit = trainy
valy_int = valy

#Image visualization to plot the changes that occurred and show the formatted image
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

#Original full-resolution image
original = Image.open(os.path.join(CELEBA_IMG_DIR, TEST_IMAGE))
axes[0].imshow(original)
axes[0].set_title(f'Original\n{original.size[0]}x{original.size[1]}')
axes[0].axis('off')

#Find which partition this image belongs to
partition = partitions[TEST_IMAGE]
split_filenames = [fn for fn, pid in partitions.items() if pid == partition]
TEST_IMAGE_IDX = split_filenames.index(TEST_IMAGE)

#Select the correct arrays based on partition
if partition == 0:
    img_rgb = trainX_rgb[TEST_IMAGE_IDX]
    img_flat = trainX_flat[TEST_IMAGE_IDX]
    img_label = trainy[TEST_IMAGE_IDX]
elif partition == 1:
    img_rgb = valX_rgb[TEST_IMAGE_IDX]
    img_flat = valX_flat[TEST_IMAGE_IDX]
    img_label = valy[TEST_IMAGE_IDX]
else:
    img_rgb = testX_rgb[TEST_IMAGE_IDX]
    img_flat = testX_flat[TEST_IMAGE_IDX]
    img_label = testy[TEST_IMAGE_IDX]

#Scaled-down RGB from cache
axes[1].imshow(img_rgb)
axes[1].set_title(f'Cached RGB\n{IMG_W}x{IMG_H}')
axes[1].axis('off')

#Greyscale version that is trained on
grey = img_flat.reshape(IMG_H, IMG_W)
axes[2].imshow(grey, cmap='gray')
axes[2].set_title(f'Greyscale Flat\n{IMG_W}x{IMG_H}')
axes[2].axis('off')

print(f"{TEST_IMAGE} — Smiling: {'Yes' if img_label == 1 else 'No'}")
plt.tight_layout()
plt.show()


#Part 1: Single Perceptron
EPOCHS = 25
LR = 0.01

print(f"\nTraining Perceptron (epochs={EPOCHS}, lr={LR})")
weights, bias, history = train_perceptron(trainX_flat, trainy_binary, EPOCHS, LR)

#Evaluate on test set
evaluate_test(testX_flat, testy_binary, weights, bias)

#Plot learning curves
plot_history(history, 'Perceptron — Precision, Recall & F1', 'perceptron_history.png')


#Part 2: Multi-Layer Perceptron
#Hidden Layers: 784 inputs -> 128 hidden -> 64 hidden -> 10 outputs
#Parameters can be changed (3990 since 57*70)
LAYER_SIZES = [3990, 128, 64, 2]
MLP_EPOCHS = 40
MLP_LR = 0.05
BATCH_SIZE = 100

#Using an enum, keep track fo the results for eahc activation function
mlp_results = {}

#Iterate along each evaluation function
for activation in ['sigmoid', 'tanh', 'relu']:
    #Use the same seed so fair comparison, only difference is activation function
    np.random.seed(7484983)

    #Get the parameters and history from training
    params, history = train_mlp(
        trainX_flat, trainy_oh,
        valX_flat, valy_oh,
        layer_sizes=LAYER_SIZES,
        activation=activation,
        epochs=MLP_EPOCHS,
        lr=MLP_LR,
        batch_size=BATCH_SIZE
    )

    #Final test set evaluation
    test_cache = forward_pass(testX_flat, params, activation)
    test_loss = cross_entropy_loss(test_cache[-1]['a'], testy_oh)
    test_acc = compute_accuracy(testX_flat, testy_oh, params, activation)

    #Get the results from the training and testing for each activation function
    mlp_results[activation] = {'params': params, 'history': history, 'test_loss': test_loss, 'test_acc': test_acc}

    print(f"\n{activation} Test Results")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")

    #Each individual plot of improvement
    plot_history(history, f'MLP ({activation}): Loss and Accuracy', f'mlp_{activation}_history.png')

#Combined plot
print("\nActivation Function Comparison")
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
for act, res in mlp_results.items():
    plt.plot(res['history']['epoch'], res['history']['val_loss'], label=act.upper(), marker='o', markersize=3)
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.title('Validation Loss by Activation Function')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for act, res in mlp_results.items():
    plt.plot(res['history']['epoch'], res['history']['val_acc'], label=act.upper(), marker='o', markersize=3)
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy by Activation Function')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('mlp_comparison.png', dpi=150)
plt.show()
print("Comparison plot saved to mlp_comparison.png")

#Final summary table
print("\nFinal Test Results Summary:")
print(f"{'Activation'} \t {'Test Loss'} \t {'Test Accuracy'}\t\n")
for act, res in mlp_results.items():
    print(f"{act.upper()}\t {res['test_loss']:>10.4f} {res['test_acc']:>14.4f}")


#Part 3: TensorFlow Deep Learning and CNN
print("Part 3: TensorFlow Deep Learning and CNN")

#Re-seed
tf.random.set_seed(7484983)

#Hyperparameters (Same as MLP, though will take much longer)
TF_EPOCHS = 40
TF_BATCH_SIZE = 100


#Converts the Keras history to the dict used for plotting in the other models, since the labels are the same, just needs reformatting
def keras_history_to_dict(keras_hist):
    n_epochs = len(keras_hist.history['loss'])
    return {
        'epoch': list(range(1, n_epochs + 1)),
        'train_loss': keras_hist.history['loss'],
        'val_loss': keras_hist.history['val_loss'],
        'train_acc': keras_hist.history['accuracy'],
        'val_acc': keras_hist.history['val_accuracy'],
    }


#Part 3.1 Deep Fully Connected Network
#The same as MLP but through the TensorFlow framework, using ReLU as it was the best preferming actiavtion function in Part 2
print("\nPart 3.1 Deep Fully Connected Network")


def build_deep_fc():
    #Initialize the model as an MLP
    model = tf.keras.Sequential([
        #Input is a layer of 784 which consists of each pixel in the image
        tf.keras.layers.Input(shape=(3990,)),

        #Hidden layer 1, specifying ReLU and the number of perceptrons in the layer, using the same architecture as MLP 784->128->64->10
        tf.keras.layers.Dense(128, activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        #Drop 30% of the neurons to prevent overfitting
        tf.keras.layers.Dropout(0.3),

        #Hidden layer 2
        tf.keras.layers.Dense(64, activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        # Output: 10 classes with softmax
        tf.keras.layers.Dense(2, activation='softmax')
    ], name='Deep_FC')

    #Then return the model with all parameters and hidden layer architecture figured out
    return model


#Build the deep network and get it's summary
fc_model = build_deep_fc()
fc_model.summary()

#Set up how everything is optimized, the loss function and metrics to review, set up the same as MLP, though note the customizability
fc_model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.05),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

#Set up how history is collected, set up hyperparameters, verbose=1 makes a nice progress bar for eahc epoch
fc_history_keras = fc_model.fit(
    trainX_flat, trainy_fit,
    validation_data=(valX_flat, valy_int),
    epochs=TF_EPOCHS,
    batch_size=TF_BATCH_SIZE,
    verbose=1)

#Get loss and accuracy after model finished and print
fc_test_loss, fc_test_acc = fc_model.evaluate(testX_flat, testy, verbose=0)
print(f"\nDeep Network TensorFlow: Test Loss: {fc_test_loss:.4f}, Test Accuracy: {fc_test_acc:.4f}")

#Put history into dict so we can plot like normal
fc_history = keras_history_to_dict(fc_history_keras)
plot_history(fc_history, title='Deep FC Network — Loss & Accuracy', filename='deep_fc_history.png')

#Count parameters for complexity comparison
fc_params_count = fc_model.count_params()
print(f"Deep FC Total Parameters: {fc_params_count:,}")


#Part 3.2 TensorFlow Convolutional Neural Network (CNN)
print("\nPart 3.2: Convolutional Neural Network")


#Build the CNN
def build_cnn():
    #Use same Sequential model, it will accept 64x64 images that are greyscale
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(70, 57, 3)),

        #Block 1: filters = the number of 3x3 filters put ontop of the image, ReLU used for the same reason as the Deep Network, it worked best for Step 2
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        #Compaction turning 28x28 to 14x14
        tf.keras.layers.MaxPooling2D((2, 2)),
        #Drop 25% of neurons to prevent overfitting
        tf.keras.layers.Dropout(0.25),

        #Block 2: Each block detect more complex patterns
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        #14x14 to 7x7
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),

        #Block 3: The most complex patterns
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.25),

        #Creates a small vector that contains the average from all the 128 feature maps of 7x7 values
        tf.keras.layers.GlobalAveragePooling2D(),

        #Classifier head
        tf.keras.layers.Dense(128, activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.Dropout(0.5),

        #Output layer classifying into 10 classes
        tf.keras.layers.Dense(2, activation='softmax')
    ], name='CNN')

    return model


#Build the CNN using all the hyperparameters in build_cnn()
cnn_model = build_cnn()

#Get the model summary
cnn_model.summary()

#Use the same learning rate adn gradient descent, los as cross entropy and accuracy as the main metric
cnn_model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.05),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

#Same as Deep Learning, using verbose to create progress bars and using previously defined hyperparameters
cnn_history_keras = cnn_model.fit(
    trainX_cnn_fit, trainy_fit,
    validation_data=(valX_cnn, valy_int),
    epochs=TF_EPOCHS,
    batch_size=TF_BATCH_SIZE,
    verbose=1)

#Get the loss and accuracy from the tets data
cnn_test_loss, cnn_test_acc = cnn_model.evaluate(testX_cnn, testy, verbose=0)
print(f"\nCNN: Test Loss: {cnn_test_loss:.4f}, Test Accuracy: {cnn_test_acc:.4f}")

#Get the history and turn it into a dict for plotting
cnn_history = keras_history_to_dict(cnn_history_keras)
plot_history(
    cnn_history,
    title='CNN — Loss & Accuracy',
    filename='cnn_history.png'
)

cnn_params_count = cnn_model.count_params()
print(f"CNN Total Parameters: {cnn_params_count:,}")


#Part 3.3 Side-by-side comparison of Deep Network and CNN
print("\nDeep Network vs CNN Comparison")
plt.figure(figsize=(14, 5))

#Plot the Validation loss in each model
plt.subplot(1, 2, 1)
plt.plot(fc_history['epoch'], fc_history['val_loss'], label='Deep FC', marker='o', markersize=3)
plt.plot(cnn_history['epoch'], cnn_history['val_loss'], label='CNN', marker='s', markersize=3)
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.title('Validation Loss: Deep FC vs CNN')
plt.legend()
plt.grid(True)

#Other subplot is the accuracy in each model over epochs
plt.subplot(1, 2, 2)
plt.plot(fc_history['epoch'], fc_history['val_acc'], label='Deep FC', marker='o', markersize=3)
plt.plot(cnn_history['epoch'], cnn_history['val_acc'], label='CNN', marker='s', markersize=3)
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy: Deep FC vs CNN')
plt.legend()
plt.grid(True)

#Plot in tight layout
plt.tight_layout()
plt.savefig('fc_vs_cnn_comparison.png', dpi=150)
plt.show()
print("Comparison plot saved to fc_vs_cnn_comparison.png")


#Part 3.4 Summary of all models
print("\nPart 3.4 Summary of all models\n")

#Best manual MLP result as max accuracy and loss
best_act = max(mlp_results, key=lambda a: mlp_results[a]['test_acc'])
best_mlp_acc = mlp_results[best_act]['test_acc']
best_mlp_loss = mlp_results[best_act]['test_loss']

#Display the chart
print(f"\n{'Model':<30} {'Test Loss':>10} {'Test Accuracy':>14} {'Parameters':>12}")
print("------------------------------------------------------------------")
print(f"{'Perceptron (binary, F1)':<30} {'N/A':>10} {'N/A':>14} {'3990':>12}")

#For each activation function
for act, res in mlp_results.items():
    label = f"Manual MLP ({act})"
    #Get the parameter listing from MLP to compare to the TensorFlow models
    manual_params = 3990*128 + 128 + 128*64 + 64 + 64*2 + 2
    print(f"{label:<30} {res['test_loss']:>10.4f} {res['test_acc']:>14.4f} {manual_params:>12,}")

print(f"{'Deep FC (TensorFlow)':<30} {fc_test_loss:>10.4f} {fc_test_acc:>14.4f} {fc_params_count:>12,}")
print(f"{'CNN (TensorFlow)':<30} {cnn_test_loss:>10.4f} {cnn_test_acc:>14.4f} {cnn_params_count:>12,}")


#Part 4: Custom Image Testing
#Using the models, upload a custom image and see how the model would predict it
def predict_custom_images(mlp_params, cnn_model):
    #Open directory to select images
    root = tk.Tk()
    root.withdraw()

    #Only allow images to be sent
    file_paths = filedialog.askopenfilenames(title='Select images to test', filetypes=[('Image files', '*.jpg *.jpeg *.png *.bmp')])

    if not file_paths:
        print("No images selected.")
        return

    print(f"Custom Image Predictions")
    #Can select multiple images, I use two
    print(f"Testing {len(file_paths)} image(s)\n")

    n_images = len(file_paths)
    fig, axes = plt.subplots(n_images, 4, figsize=(14, 4 * n_images))
    if n_images == 1:
        axes = [axes]

    #For each image in the file, open and make a copy of the coloured original
    for idx, path in enumerate(file_paths):
        img = Image.open(path).convert('RGB')
        original = img.copy()

        #Resize the image
        img_resized = img.resize((57, 70))
        img_arr = np.array(img_resized, dtype='float32') / 255.0

        #Greyscale + flatten for MLP
        grey = (img_arr[..., 0] + img_arr[..., 1] + img_arr[..., 2]) / 3
        flat = grey.reshape(1, -1)

        #RGB for CNN
        rgb = img_arr[np.newaxis, ...]

        #MLP Prediction
        mlp_cache = forward_pass(flat, mlp_params, 'relu')
        mlp_conf = mlp_cache[-1]['a'][0]
        mlp_pred = np.argmax(mlp_conf)
        mlp_label = f"{'Smiling' if mlp_pred == 1 else 'Not Smiling'}\n({mlp_conf[mlp_pred]*100:.1f}%)"

        #CNN Prediction
        cnn_conf = cnn_model.predict(rgb, verbose=0)[0]
        cnn_pred = np.argmax(cnn_conf)
        cnn_label = f"{'Smiling' if cnn_pred == 1 else 'Not Smiling'}\n({cnn_conf[cnn_pred]*100:.1f}%)"

        #Get te file name for plot title
        filename = os.path.basename(path)

        #Original
        axes[idx][0].imshow(original)
        axes[idx][0].set_title(f'Original\n{filename}', fontsize=9)
        axes[idx][0].axis('off')

        #Greyscale and scaled-down
        axes[idx][1].imshow(grey, cmap='gray')
        axes[idx][1].set_title('Preprocessed Input', fontsize=9)
        axes[idx][1].axis('off')

        #MLP result
        axes[idx][2].imshow(grey, cmap='gray')
        axes[idx][2].set_title(f'Manual MLP (ReLU)\n{mlp_label}', fontsize=9, color='green' if mlp_pred == 1 else 'red')
        axes[idx][2].axis('off')

        #CNN result
        axes[idx][3].imshow(img_resized)
        axes[idx][3].set_title(f'CNN\n{cnn_label}', fontsize=9, color='green' if cnn_pred == 1 else 'red')
        axes[idx][3].axis('off')

        print(f"Image: {filename}")
        print(f"MLP (ReLU): {mlp_label.replace(chr(10), ' ')}")
        print(f"CNN: {cnn_label.replace(chr(10), ' ')}")
        print()

    plt.suptitle('Custom Image Predictions — MLP vs CNN', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('custom_predictions.png', dpi=150)
    plt.show()
    print("Saved to custom_predictions.png")


#Call using ReLU MLP params specifically
predict_custom_images(
    mlp_params=mlp_results['relu']['params'],
    cnn_model=cnn_model
)


#Part 5: Showing False Negatives
def show_false_negatives(model_name, predictions, true_labels, image_array, n):
    #Find indices where model predicted 0 (not smiling) but true label is 1 (smiling), since we can expect the model is not perfect, there will always be some
    false_neg_indices = np.where((predictions == 0) & (true_labels == 1))[0]
    print(f"\n{model_name} False Negatives: {len(false_neg_indices)} total")

    #Take up to n examples
    show_indices = false_neg_indices[:n]

    fig, axes = plt.subplots(1, len(show_indices), figsize=(3 * len(show_indices), 4))
    if len(show_indices) == 1:
        axes = [axes]

    #For each image in the set of examples add to total graph for each model's FNs
    for i, idx in enumerate(show_indices):
        img = image_array[idx].astype(np.float32)
        axes[i].imshow(img)
        axes[i].set_title(f'idx {idx}\nActual: Smiling\nPredicted: Not Smiling', fontsize=12)
        axes[i].axis('off')

    plt.suptitle(f'{model_name} False Negatives')
    plt.tight_layout()
    plt.savefig(f'false_negatives_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.show()
    print(f"Saved to false_negatives_{model_name.lower().replace(' ', '_')}.png")


#Get CNN predictions on test set
cnn_test_preds_raw = cnn_model.predict(testX_cnn, verbose=0)
cnn_test_preds = np.argmax(cnn_test_preds_raw, axis=1)

#Get MLP ReLU predictions on test set
mlp_cache = forward_pass(testX_flat, mlp_results['relu']['params'], 'relu')
mlp_test_preds = np.argmax(mlp_cache[-1]['a'], axis=1)

#Show false negatives for each
show_false_negatives('CNN', cnn_test_preds, testy, testX_rgb, 5)
show_false_negatives('Manual MLP ReLU', mlp_test_preds, testy, testX_rgb, 5)