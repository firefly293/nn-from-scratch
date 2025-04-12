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
    Matrix biases;   // Biases of the layer
    Matrix outputs; // Activations of the neurons in the layer, used for backpropagation
} FFNNLayer;

// Structure to represent a feedforward neural network
typedef struct {
    int input_dim;  // Number of input features
    int output_dim; // Number of output features
    int num_layers;  // Number of layers in the network
    FFNNLayer *layers;   // Array of layers
} FFNN;

// Function to create a new fully connected layer
FFNNLayer ffnn_create_layer(int in_features, int out_features, int seed);

// Function to free the memory allocated for a fully connected layer
void ffnn_free_layer(FFNNLayer *p_layer);

// Function to create a new feedforward neural network
FFNN ffnn_create(int input_dim, int num_layers, int* layer_dims, int seed);

// Function to free the memory allocated for a feedforward neural network
void ffnn_free(FFNN *p_ffnn);

// Function to perform forward propagation through the network
void ffnn_forward(FFNN *p_ffnn, Matrix input);


#endif
