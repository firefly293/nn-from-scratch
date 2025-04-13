#include <stdio.h>
#include <stdlib.h>

#include "../include/nn/ffnn.h"

int main() {
    int seed = 7;

    // Create a FFNN trained on the XOR problem
    // Input: 2, Hidden: 5, Output: 1
    int input_dim = 2;
    int layer_dims[] = { 5, 1};
    int num_layers = sizeof(layer_dims) / sizeof(layer_dims[0]);

    // Create the feedforward neural network
    FFNN ffnn = ffnn_create(input_dim, num_layers, layer_dims, seed,
                            approx_sigmoid_mat,
                            approx_sigmoid_derivative,
                            approx_sigmoid_mat,
                            approx_sigmoid_derivative);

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

    // Create training data for the XOR problem
    Matrix x[4];
    x[0] = mat_create_zeros(2, 1); // [0, 0]
    x[1] = mat_create_zeros(2, 1); // [0, 1]
    x[2] = mat_create_zeros(2, 1); // [1, 0]
    x[3] = mat_create_zeros(2, 1); // [1, 1]

    *mat_idx(x[1], 1, 0) = 1.0;
    *mat_idx(x[2], 0, 0) = 1.0;
    *mat_idx(x[3], 1, 0) = 1.0;
    *mat_idx(x[3], 0, 0) = 1.0;

    Matrix y_true[4];
    y_true[0] = mat_create_zeros(1, 1); // [0]
    y_true[1] = mat_create_zeros(1, 1); // [1]
    y_true[2] = mat_create_zeros(1, 1); // [1]
    y_true[3] = mat_create_zeros(1, 1); // [0]

    *mat_idx(y_true[1], 0, 0) = 1.0;
    *mat_idx(y_true[2], 0, 0) = 1.0;



    // Train the network
    int batch_size = 1;
    int num_epochs = 10000;
    dtype learning_rate = 0.01;
    ffnn_train(&ffnn, 4, x, y_true, num_epochs, learning_rate, batch_size, 1);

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

    int example = 3;
    ffnn_forward(&ffnn, x[example]);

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
    // ffnn_forward(&ffnn, x[example]);
    ffnn_backprop(&ffnn, x[example], y_true[example]);
    // ffnn_backprop_batch(&ffnn, 4, x, y_true);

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

    // Predict the output for each of the training data
    for (int i = 0; i < 4; i++) {
        ffnn_forward(&ffnn, x[i]);
        printf("Predicted output for input %d:\n", i);
        mat_print(ffnn.layers[ffnn.num_layers - 1].activations);
    }


    // Free the memory allocated for the neural network
    ffnn_free(&ffnn);

    // Free x and y_true
    for (int i = 0; i < 4; i++) {
        mat_free(&x[i]);
        mat_free(&y_true[i]);
    }

    return EXIT_SUCCESS;
}
