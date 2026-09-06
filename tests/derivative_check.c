#include <stdio.h>
#include "../include/nn/activation.h"

int main() {
    printf("approx_sigmoid(0) = %f\n", approx_sigmoid(0));
    printf("approx_sigmoid_derivative(0) = %f\n", approx_sigmoid_derivative(0));
    
    printf("approx_sigmoid(2) = %f\n", approx_sigmoid(2));
    printf("approx_sigmoid_derivative(2) = %f\n", approx_sigmoid_derivative(2));
    
    return 0;
}
