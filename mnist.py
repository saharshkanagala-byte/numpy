import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml


# Layers
class Layer:
  def __init__(self):
    self.input = None
    self.output = None
  def forward(self, input):
    pass
  def backward(self, output_gradient, learning_rate):
    pass


class Dense(Layer):
  def __init__(self, input_size, output_size):
    self.weights = np.random.randn(output_size, input_size) / np.sqrt(input_size)
    self.bias = np.zeros((output_size, 1))
  def forward(self, input):
    self.input = input
    return np.dot(self.weights, self.input) + self.bias
  def backward(self, output_gradient, learning_rate):
    weights_gradient = np.dot(output_gradient, self.input.T)
    input_gradient = np.dot(self.weights.T, output_gradient)
    self.weights -= learning_rate * weights_gradient
    self.bias -= learning_rate * output_gradient
    return input_gradient


class Activation(Layer):
  def __init__(self, activation, activation_prime):
    self.activation = activation
    self.activation_prime = activation_prime
  def forward(self, input):
    self.input = input
    return self.activation(self.input)
  def backward(self, output_gradient, learning_rate):
    return np.multiply(output_gradient, self.activation_prime(self.input))


class Tanh(Activation):
  def __init__(self):
    super().__init__(np.tanh, lambda x: 1 - np.tanh(x) ** 2)


def mse(y_true, y_pred):
  return np.mean(np.power(y_true - y_pred, 2))

def mse_prime(y_true, y_pred):
  return 2 * (y_pred - y_true) / np.size(y_true)

def predict(network, x):
  output = x
  for layer in network:
    output = layer.forward(output)
  return output


# Data (downloads on the first run)
print('Loading MNIST...')
images, labels = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
images = images.reshape(-1, 784, 1) / 255
targets = np.eye(10)[labels.astype(int)].reshape(-1, 10, 1)

X, Y = images[:60000], targets[:60000]
X_test, Y_test = images[60000:], targets[60000:]

# Network
network = [
  Dense(784, 64),
  Tanh(),
  Dense(64, 10),
  Tanh()
]

# Training
epochs = 300
learning_rate = 0.1

for e in range(epochs):
  error = 0
  for x, y in zip(X, Y):
    output = predict(network, x)
    error += mse(y, output)
    grad = mse_prime(y, output)
    for layer in reversed(network):
      grad = layer.backward(grad, learning_rate)
  print('%d/%d, error=%f' % (e + 1, epochs, error / len(X)))

# Testing
correct = 0
for x, y in zip(X_test, Y_test):
  correct += np.argmax(predict(network, x)) == np.argmax(y)
print(f'accuracy: {correct / len(X_test):.2%}')

