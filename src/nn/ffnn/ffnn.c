#include <stdio.h>
#include <stdlib.h>

#include "../../../include/nn/ffnn.h"

FFNNLayer ffnn_create_layer(int in_features, int out_features, int seed) {
    FFNNLayer layer;
    layer.in_features = in_features;
    layer.out_features = out_features;

    // Initialize weights and biases
    layer.weights = mat_create_rand(out_features, in_features, -0.5, 0.5, seed);
    layer.weights_grad = mat_create_zeros(out_features, in_features);
    layer.biases = mat_create_rand(out_features, 1, -0.5, 0.5, seed);
    layer.biases_grad = mat_create_zeros(out_features, 1);
    layer.outputs = mat_create_zeros(out_features, 1);
    layer.outputs_grad = mat_create_zeros(out_features, 1);
    layer.activations = mat_create_zeros(out_features, 1);
    layer.activations_grad = mat_create_zeros(out_features, 1);

    return layer;
}

void ffnn_free_layer(FFNNLayer *p_layer) {
    mat_free(&p_layer->weights);
    mat_free(&p_layer->weights_grad);
    mat_free(&p_layer->biases);
    mat_free(&p_layer->biases_grad);
    mat_free(&p_layer->outputs);
    mat_free(&p_layer->outputs_grad);
    mat_free(&p_layer->activations);
    mat_free(&p_layer->activations_grad);
    p_layer->in_features = 0;
    p_layer->out_features = 0;
}

FFNN ffnn_create(int input_dim, int num_layers, int* layer_dims, int seed,
                 activation_func activation, 
                 activation_derivative_func activation_derivative, 
                 activation_func output_activation, 
                 activation_derivative_func output_activation_derivative) {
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

    // Set activation functions
    ffnn.activation = activation;
    ffnn.activation_derivative = activation_derivative;

    ffnn.output_activation = output_activation;
    ffnn.output_activation_derivative = output_activation_derivative;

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
        Matrix current_input = (i == 0) ? input : p_ffnn->layers[i - 1].activations;
        mat_mult_inplace(&layer->outputs, layer->weights, current_input);
        mat_add(&layer->outputs, layer->biases);

        // Apply activation function
        mat_copy(&layer->activations, layer->outputs);
        if (i < p_ffnn->num_layers - 1) {
            p_ffnn->activation(&layer->activations);
        }
        else {
            p_ffnn->output_activation(&layer->activations);
        }
    }
}

void ffnn_zero_grad(FFNN *p_ffnn) {
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];
        for (int j = 0; j < layer->weights.rows; j++) {
            for (int k = 0; k < layer->weights.cols; k++) {
                *mat_idx(layer->weights_grad, j, k) = 0.0;
            }
        }
        for (int j = 0; j < layer->biases.rows; j++) {
            *mat_idx(layer->biases_grad, j, 0) = 0.0;
        }
        for (int j = 0; j < layer->outputs.rows; j++) {
            *mat_idx(layer->outputs_grad, j, 0) = 0.0;
        }
        for (int j = 0; j < layer->activations.rows; j++) {
            *mat_idx(layer->activations_grad, j, 0) = 0.0;
        }
    }
}

void ffnn_backprop(FFNN *p_ffnn, Matrix x, Matrix y_true) {
    if (y_true.rows != p_ffnn->output_dim || y_true.cols != 1) {
        fprintf(stderr, "True output dimensions do not match the network's output dimension\n");
        exit(EXIT_FAILURE);
    }
    if (x.rows != p_ffnn->input_dim || x.cols != 1) {
        fprintf(stderr, "Input dimensions do not match the network's input dimension\n");
        exit(EXIT_FAILURE);
    }

    // Zero out the intermediate gradients for this sample
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];
        for (int j = 0; j < layer->outputs_grad.size; j++) {
            layer->outputs_grad.data[j] = 0.0;
        }
        for (int j = 0; j < layer->activations_grad.size; j++) {
            layer->activations_grad.data[j] = 0.0;
        }
    }

    Matrix y_pred = p_ffnn->layers[p_ffnn->num_layers - 1].activations;

    // Compute the gradient of the loss with respect to the activations of the last layer
    // Assuming a simple mean squared error loss
    // MSE = 1/n * sum((y_pred - y_true)^2)
    // Gradient = 2/n * (y_pred - y_true)
    for (int i = 0; i < y_pred.rows; i++) {
        *mat_idx(p_ffnn->layers[p_ffnn->num_layers - 1].activations_grad, i, 0) += 
            2.0 / (dtype)y_pred.rows * 
            (*mat_idx(y_pred, i, 0) - *mat_idx(y_true, i, 0));
    }

    // Backpropagation through the layers
    for (int i = p_ffnn->num_layers - 1; i >= 0; i--) {
        FFNNLayer *layer = &p_ffnn->layers[i];

        // compute the gradient of the outputs
        // which is activations_grad * derivative of the activation function
        activation_derivative_func cur_activation_derivative = (i == p_ffnn->num_layers - 1) ?
            p_ffnn->output_activation_derivative : p_ffnn->activation_derivative;
        for (int j = 0; j < layer->outputs_grad.rows; j++) {
            *mat_idx(layer->outputs_grad, j, 0) += 
                *mat_idx(layer->activations_grad, j, 0) * 
                cur_activation_derivative(*mat_idx(layer->outputs, j, 0));
        }

        // compute the gradient of the biases
        // biases_grad = outputs_grad
        mat_add(&layer->biases_grad, layer->outputs_grad);

        // Compute the gradient of the weights
        // weights_grad = outputs_grad * (previous layer activations)^T
        // Another way of putting it: W_ij is output_grad[i] * prev_activations[j]
        Matrix prev_activations = (i == 0) ? x : p_ffnn->layers[i - 1].activations;
        for (int j = 0; j < layer->weights_grad.rows; j++) {
            for (int k = 0; k < layer->weights_grad.cols; k++) {
                *mat_idx(layer->weights_grad, j, k) += 
                    *mat_idx(layer->outputs_grad, j, 0) * 
                    *mat_idx(prev_activations, k, 0);
            }
        }


        // Compute the gradient of the activations of the previous layer
        if (i == 0) {
            break;
        }

        // prev_activations_grad = weights^T * outputs_grad
        // Another way of putting it: A_i is the sum of each weight in its column multiplied by the output_grad
        FFNNLayer* prev_layer = &p_ffnn->layers[i - 1];
        for (int j = 0; j < prev_layer->activations_grad.rows; j++) {
            for (int k = 0; k < layer->weights.rows; k++) {
                *mat_idx(prev_layer->activations_grad, j, 0) += 
                    *mat_idx(layer->weights, k, j) * 
                    *mat_idx(layer->outputs_grad, k, 0);
            }
        }

    }


}


dtype ffnn_loss(Matrix y_pred, Matrix y_true) {
    if (y_pred.rows != y_true.rows || y_pred.cols != y_true.cols) {
        fprintf(stderr, "Predicted and true output dimensions do not match\n");
        exit(EXIT_FAILURE);
    }
    dtype loss = 0.0;
    for (int i = 0; i < y_pred.rows; i++) {
        loss += (*mat_idx(y_pred, i, 0) - *mat_idx(y_true, i, 0)) *
                (*mat_idx(y_pred, i, 0) - *mat_idx(y_true, i, 0));
    }
    return loss / (dtype)y_pred.rows;
}

dtype ffnn_backprop_batch(FFNN *p_ffnn, int batch_size, Matrix* x, Matrix* y_true) {
    ffnn_zero_grad(p_ffnn);
    dtype loss = 0.0;
    // Accumulate gradients for each training example
    for (int i = 0; i < batch_size; i++) {
        ffnn_forward(p_ffnn, x[i]);
        loss += ffnn_loss(p_ffnn->layers[p_ffnn->num_layers - 1].activations, y_true[i]);
        ffnn_backprop(p_ffnn, x[i], y_true[i]);
    }
    // Average the loss over the batch
    loss /= (dtype)batch_size;

    // Average the gradients over the batch
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];
        for (int j = 0; j < layer->weights_grad.size; j++) {
            layer->weights_grad.data[j] /= (dtype)batch_size;
        }
        for (int j = 0; j < layer->biases_grad.size; j++) {
            layer->biases_grad.data[j] /= (dtype)batch_size;
        }
        for (int j = 0; j < layer->outputs_grad.size; j++) {
            layer->outputs_grad.data[j] /= (dtype)batch_size;
        }
        for (int j = 0; j < layer->activations_grad.size; j++) {
            layer->activations_grad.data[j] /= (dtype)batch_size;
        }
    }

    return loss;
}

void ffnn_step(FFNN *p_ffnn, dtype learning_rate) {
    for (int i = 0; i < p_ffnn->num_layers; i++) {
        FFNNLayer *layer = &p_ffnn->layers[i];
        mat_mult_scalar(&layer->weights_grad, -learning_rate);
        mat_mult_scalar(&layer->biases_grad, -learning_rate);
        mat_add(&layer->weights, layer->weights_grad);
        mat_add(&layer->biases, layer->biases_grad);
    }
}

void ffnn_train(FFNN *p_ffnn, int num_data, Matrix* x, Matrix* y_true, int num_epochs, dtype learning_rate, int batch_size, int verbose) {
    for (int epoch = 0; epoch < num_epochs; epoch++) {
        dtype total_loss = 0.0;
        for (int i = 0; i < num_data; i += batch_size) {
            int current_batch_size = (i + batch_size > num_data) ? num_data - i : batch_size;
            dtype batch_loss = ffnn_backprop_batch(p_ffnn, current_batch_size, &x[i], &y_true[i]);
            total_loss += batch_loss * current_batch_size;
            // Update weights and biases
            ffnn_step(p_ffnn, learning_rate);
        }
        dtype loss = total_loss / num_data;

        if (verbose) {
            printf("Epoch %d/%d, Loss: %.4f\n", epoch + 1, num_epochs, loss);
        }
    }
}
