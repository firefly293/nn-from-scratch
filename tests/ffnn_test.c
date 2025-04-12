#include <stdio.h>
#include <stdlib.h>

#include "../include/nn/ffnn.h"

int main() {
    int seed = 1;

    // Create a FFNN trained on the XOR problem
    // Input: 2, Hidden: 2, Output: 1
    int input_dim = 2;
    int layer_dims[] = { 2, 1};
    int num_layers = sizeof(layer_dims) / sizeof(layer_dims[0]);

    // Create the feedforward neural network
    FFNN ffnn = ffnn_create(input_dim, num_layers, layer_dims, seed);

    // Print each layer and its weights and biases
    printf("Feedforward Neural Network:\n");
    for (int i = 0; i < ffnn.num_layers; i++) {
        FFNNLayer layer = ffnn.layers[i];
        printf("Layer %d:\n", i);
        printf("Weights:\n");
        mat_print(layer.weights);
        printf("Biases:\n");
        mat_print(layer.biases);
        printf("\n");
    }

    // Create a sample input and output for the XOR problem
    // Input: [0, 0], Output: [0]
    Matrix x = mat_create_zeros(input_dim, 1);
    Matrix y_true = mat_create_zeros(1, 1);

    ffnn_forward(&ffnn, x);

    printf("\nForward pass output:\n");
    for (int i = 0; i < ffnn.num_layers; i++) {
        FFNNLayer layer = ffnn.layers[i];
        printf("Layer %d:\n", i);
        printf("Outputs:\n");
        mat_print(layer.outputs);
        printf("Activations:\n");
        mat_print(layer.activations);
        printf("\n");
    }

    // Perform backpropagation
    ffnn_zero_grad(&ffnn);
    ffnn_backprop(&ffnn, x, y_true);

    printf("\nBackpropagation gradients:\n");
    for (int i = 0; i < ffnn.num_layers; i++) {
        FFNNLayer layer = ffnn.layers[i];
        printf("Layer %d:\n", i);
        printf("Weights gradient:\n");
        mat_print(layer.weights_grad);
        printf("Biases gradient:\n");
        mat_print(layer.biases_grad);
        printf("Outputs gradient:\n");
        mat_print(layer.outputs_grad);
        printf("Activations gradient:\n");
        mat_print(layer.activations_grad);
        printf("\n");
    }


    // Free the memory allocated for the neural network
    ffnn_free(&ffnn);

    return EXIT_SUCCESS;
}
