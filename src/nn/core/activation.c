#include <stdio.h>
#include <stdlib.h>

#include "../../../include/linalg.h"
#include "../../../include/nn/activation.h"

dtype fabs(dtype x) {
    return x < 0 ? -x : x;
}

dtype relu(dtype x) {
    return x > 0 ? x : 0;
}

void relu_mat(Matrix *p_mat) {
    for (int i = 0; i < p_mat->size; i++) {
        p_mat->data[i] = relu(p_mat->data[i]);
    }
}

dtype relu_derivative(dtype x) {
    return x >= 0 ? 1 : 0;
}

dtype leaky_relu(dtype x) {
    dtype alpha = 0.01;
    return x > 0 ? x : alpha * x;
}

void leaky_relu_mat(Matrix *p_mat) {
    for (int i = 0; i < p_mat->size; i++) {
        p_mat->data[i] = leaky_relu(p_mat->data[i]);
    }
}

dtype leaky_relu_derivative(dtype x) {
    dtype alpha = 0.01;
    return x > 0 ? 1 : alpha;
}

dtype approx_sigmoid(dtype x) {
    return 0.5 * (1.0 + (x / (1.0 + fabs(x))));
}

void approx_sigmoid_mat(Matrix *p_mat) {
    for (int i = 0; i < p_mat->size; i++) {
        p_mat->data[i] = approx_sigmoid(p_mat->data[i]);
    }
}

dtype approx_sigmoid_derivative(dtype x) {
    return 0.5 / ((1.0 + fabs(x)) * (1.0 + fabs(x)));
}

dtype identity(dtype x) {
    return x;
}

void identity_mat(Matrix *p_mat) {
    // No operation needed for identity activation
    return;
}

dtype identity_derivative(dtype x) {
    return 1;
}
