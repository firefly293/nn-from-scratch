#include <stdio.h>
#include <stdlib.h>

#include "../../../include/nn/ffnn.h"

FFNNLayer ffnn_create_layer(int in_features, int out_features) {
    FFNNLayer layer;
    layer.in_features = in_features;
    layer.out_features = out_features;

    // Initialize weights and biases
    layer.weights = mat_create_rand(out_features, in_features, -0.5, 0.5, 0);
    layer.biases = mat_create_rand(out_features, 1, -0.5, 0.5, 0);

    return layer;
}

void ffnn_free_layer(FFNNLayer *p_layer) {
    mat_free(&p_layer->weights);
    mat_free(&p_layer->biases);
    p_layer->in_features = 0;
    p_layer->out_features = 0;
}

FFNN ffnn_create(int input_dim, int num_layers, int* layer_dims) {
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
        ffnn.layers[i] = ffnn_create_layer(in_features, out_features);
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

Matrix ffnn_forward(FFNN *p_ffnn, Matrix input) {
    Matrix output = input;
    Matrix output_tmp;
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];

        // Compute the linear transformation
        output_tmp = mat_mult(layer->weights, output);
        mat_free(&output);
        output = output_tmp;
        mat_add(&output, layer->biases);

        // Apply activation function (ReLU) except for the last layer
        if (i < p_ffnn->num_layers - 1) {
            relu_mat(&output);
        }
    }

    return output;
}
