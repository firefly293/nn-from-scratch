#include <stdio.h>
#include <stdlib.h>

#include "../../../include/nn/ffnn.h"

FFNNLayer ffnn_create_layer(int in_features, int out_features, int seed) {
    FFNNLayer layer;
    layer.in_features = in_features;
    layer.out_features = out_features;

    // Initialize weights and biases
    layer.weights = mat_create_rand(out_features, in_features, -0.5, 0.5, seed);
    layer.biases = mat_create_rand(out_features, 1, -0.5, 0.5, seed);
    layer.outputs = mat_create_zeros(out_features, 1);

    return layer;
}

void ffnn_free_layer(FFNNLayer *p_layer) {
    mat_free(&p_layer->weights);
    mat_free(&p_layer->biases);
    mat_free(&p_layer->outputs);
    p_layer->in_features = 0;
    p_layer->out_features = 0;
}

FFNN ffnn_create(int input_dim, int num_layers, int* layer_dims, int seed) {
    FFNN ffnn;
    ffnn.input_dim = input_dim;
    ffnn.num_layers = num_layers;
    ffnn.output_dim = layer_dims[num_layers - 1];

    // Allocate memory for layers
    ffnn.layers = (FFNNLayer *)malloc(num_layers * sizeof(FFNNLayer));
    if (ffnn.layers == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // Create each layer
    for (int i = 0; i < num_layers; i++) {
        int in_features = (i == 0) ? input_dim : layer_dims[i - 1];
        int out_features = layer_dims[i];
        ffnn.layers[i] = ffnn_create_layer(in_features, out_features, seed);
    }

    return ffnn;
}

void ffnn_free(FFNN *p_ffnn) {
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        ffnn_free_layer(&p_ffnn->layers[i]);
    }
    free(p_ffnn->layers);
    p_ffnn->input_dim = 0;
    p_ffnn->output_dim = 0;
    p_ffnn->num_layers = 0;
}

void ffnn_forward(FFNN *p_ffnn, Matrix input) {
    if (input.rows != p_ffnn->input_dim || input.cols != 1) {
        fprintf(stderr, "Input dimensions do not match the network's input dimension\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];
        Matrix current_input = (i == 0) ? input : p_ffnn->layers[i - 1].outputs;
        layer->outputs = mat_mult(layer->weights, current_input);
        mat_add(&layer->outputs, layer->biases);

        // Apply activation function (ReLU) except on last layer
        if (i < p_ffnn->num_layers - 1) {
            relu_mat(&layer->outputs);
        }
    }
}
