#include <stdio.h>
#include <stdlib.h>

#include "../include/nn/ffnn.h"

int main() {
    printf("--- VERIFICATION 1: Weight Initialization Duplicate Seeds ---\n");
    int seed = 42;
    int input_dim = 2;
    int layer_dims[] = {3, 3};
    FFNN net = ffnn_create(input_dim, 2, layer_dims, seed,
                           approx_sigmoid_mat, approx_sigmoid_derivative,
                           approx_sigmoid_mat, approx_sigmoid_derivative);
    
    printf("Layer 0 weights:\n");
    mat_print(net.layers[0].weights);
    printf("Layer 1 weights:\n");
    mat_print(net.layers[1].weights);
    
    printf("\n--- VERIFICATION 2: Forward Propagation Uses Pre-activations instead of Activations ---\n");
    // Pass input [1.0, 1.0]
    Matrix input = mat_create_zeros(2, 1);
    *mat_idx(input, 0, 0) = 1.0;
    *mat_idx(input, 1, 0) = 1.0;

    ffnn_forward(&net, input);
    printf("Layer 0 output (z0):\n");
    mat_print(net.layers[0].outputs);
    printf("Layer 0 activation (a0):\n");
    mat_print(net.layers[0].activations);

    // Compute expected Layer 1 output if input was layer 0 outputs (z0) vs layer 0 activations (a0)
    Matrix expected_from_z0 = mat_mult(net.layers[1].weights, net.layers[0].outputs);
    mat_add(&expected_from_z0, net.layers[1].biases);
    
    Matrix expected_from_a0 = mat_mult(net.layers[1].weights, net.layers[0].activations);
    mat_add(&expected_from_a0, net.layers[1].biases);

    printf("Actual Layer 1 output (z1):\n");
    mat_print(net.layers[1].outputs);

    printf("Expected Layer 1 output if W1 * z0 + b1:\n");
    mat_print(expected_from_z0);

    printf("Expected Layer 1 output if W1 * a0 + b1 (correct non-linear behavior):\n");
    mat_print(expected_from_a0);

    printf("\n--- VERIFICATION 3: Stale intermediate gradients & Accumulation in ffnn_backprop ---\n");
    ffnn_zero_grad(&net);
    Matrix y_true = mat_create_zeros(3, 1);
    *mat_idx(y_true, 0, 0) = 1.0;

    // Call backprop once
    ffnn_backprop(&net, input, y_true);
    printf("Layer 0 outputs_grad after 1st sample:\n");
    mat_print(net.layers[0].outputs_grad);

    // Call backprop second time without zeroing grad (simulating mini-batch loop inside ffnn_backprop_batch)
    ffnn_backprop(&net, input, y_true);
    printf("Layer 0 outputs_grad after 2nd sample (without zeroing grad):\n");
    mat_print(net.layers[0].outputs_grad);

    // Free memory
    mat_free(&input);
    mat_free(&y_true);
    mat_free(&expected_from_z0);
    mat_free(&expected_from_a0);
    ffnn_free(&net);

    return 0;
}
