#include <stdio.h>
#include <stdlib.h>

#include "../../../include/linalg.h"
#include "../../../include/nn/activation.h"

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
