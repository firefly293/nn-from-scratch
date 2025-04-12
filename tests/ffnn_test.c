#include <stdio.h>
#include <stdlib.h>

#include "../include/nn/ffnn.h"

int main() {
    // Define the dimensions of the layers
    int input_dim = 3;
    int layer_dims[] = {5, 2}; // Example: 3 input features, 5 hidden units, 2 output features
    int num_layers = sizeof(layer_dims) / sizeof(layer_dims[0]);

    int seed = 1;

    // Create a feedforward neural network
    FFNN ffnn = ffnn_create(3, num_layers, layer_dims, seed);

    // Print the dimensions of the layers
    for (int i = 0; i < num_layers; i++) {
        printf("Layer %d: %d -> %d\n", i + 1, ffnn.layers[i].in_features, ffnn.layers[i].out_features);
        mat_print(ffnn.layers[i].weights);
    }

    // Test forward propagation
    Matrix input = mat_create_rand(input_dim, 1, -1, 1, seed);
    printf("Input matrix:\n");
    mat_print(input);

    ffnn_forward(&ffnn, input);
    printf("Output matrix at each layer after forward propagation:\n");
    for (int i = 0; i < num_layers; i++) {
        printf("Layer %d output:\n", i + 1);
        mat_print(ffnn.layers[i].activations);
    }

    // Free the memory allocated for the neural network
    ffnn_free(&ffnn);

    return EXIT_SUCCESS;
}
