#include <stdio.h>
#include <stdlib.h>

#include "../include/linalg.h"
#include "../include/nn/activation.h"

int main() {

    Matrix mat = mat_create_rand(4, 4, -2, 2, 0);
    printf("Original matrix:\n");
    mat_print(mat);
    relu_mat(&mat);
    printf("Matrix after ReLU activation:\n");
    mat_print(mat);

    mat_free(&mat);

    return EXIT_SUCCESS;
}
