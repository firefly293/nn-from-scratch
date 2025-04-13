#ifndef _FFNN_H_INCLUDED
#define _FFNN_H_INCLUDED
#include <stdio.h>
#include <stdlib.h>

#include "../linalg.h"
#include "activation.h"


// Structure to represent a fully connected layer
typedef struct {
    int in_features;
    int out_features;

    Matrix weights;  // Weights of the layer
    Matrix weights_grad; // Gradient of the weights
    
    Matrix biases;   // Biases of the layer
    Matrix biases_grad; // Gradient of the biases

    Matrix outputs; // Activations of the neurons in the layer, used for backpropagation
    Matrix outputs_grad; // Gradient of the outputs

    Matrix activations; // Activations of the layer
    Matrix activations_grad; // Gradient of the activations
} FFNNLayer;

// Structure to represent a feedforward neural network
typedef struct {
    int input_dim;  // Number of input features
    int output_dim; // Number of output features

    int num_layers;  // Number of layers in the network
    FFNNLayer *layers;   // Array of layers

    activation_func activation; // Activation function for all layers except the last
    activation_derivative_func activation_derivative; // Derivative of the activation function

    activation_func output_activation; // Activation function for the last layer
    activation_derivative_func output_activation_derivative; // Derivative of the activation function for the last layer

} FFNN;

// Function to create a new fully connected layer
FFNNLayer ffnn_create_layer(int in_features, int out_features, int seed);

// Function to free the memory allocated for a fully connected layer
void ffnn_free_layer(FFNNLayer *p_layer);

// Function to create a new feedforward neural network
FFNN ffnn_create(int input_dim, int num_layers, int* layer_dims, int seed,
                 activation_func activation, 
                 activation_derivative_func activation_derivative, 
                 activation_func output_activation, 
                 activation_derivative_func output_activation_derivative);

// Function to free the memory allocated for a feedforward neural network
void ffnn_free(FFNN *p_ffnn);

// Function to perform forward propagation through the network
void ffnn_forward(FFNN *p_ffnn, Matrix input);

// Function to zero out the gradients of the weights and biases
void ffnn_zero_grad(FFNN *p_ffnn);

// Function to perform backpropagation through the network and compute gradients for a single training example
void ffnn_backprop(FFNN *p_ffnn, Matrix x,  Matrix y_true);

// Function to compute the loss between the predicted and true outputs
dtype ffnn_loss(Matrix y_pred, Matrix y_true);

// Function to perform backpropagation through the network and compute gradients for a batch of training examples, returns the loss
dtype ffnn_backprop_batch(FFNN *p_ffnn, int batch_size, Matrix* x, Matrix* y_true);

// Function to update the weights and biases using the computed gradients
void ffnn_step(FFNN *p_ffnn, dtype learning_rate);

// Function to train the FFNN
// Takes in the training data, the number of epochs, the learning rate, and the batch size
void ffnn_train(FFNN *p_ffnn, int num_data, Matrix* x, Matrix* y_true, int num_epochs, dtype learning_rate, int batch_size, int verbose);

#endif
