#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../include/nn/ffnn.h"

// Helper to check if a point is inside the triangle: A(0.2, 0.2), B(0.8, 0.2), C(0.5, 0.8)
int is_inside_triangle(double px, double py) {
    double ax = 0.2, ay = 0.2;
    double bx = 0.8, by = 0.2;
    double cx = 0.5, cy = 0.8;

    double d1 = (bx - ax)*(py - ay) - (by - ay)*(px - ax);
    double d2 = (cx - bx)*(py - by) - (cy - by)*(px - bx);
    double d3 = (ax - cx)*(py - cy) - (ay - cy)*(px - cx);

    int has_neg = (d1 < 0) || (d2 < 0) || (d3 < 0);
    int has_pos = (d1 > 0) || (d2 > 0) || (d3 > 0);

    return !(has_neg && has_pos);
}

int main() {
    int seed = 1234;
    srand(seed);

    int num_data = 1000;
    Matrix *x = malloc(num_data * sizeof(Matrix));
    Matrix *y_true = malloc(num_data * sizeof(Matrix));

    int positive_count = 0;

    // Generate random 2D points in [0, 1] x [0, 1]
    for (int i = 0; i < num_data; i++) {
        x[i] = mat_create_zeros(2, 1);
        y_true[i] = mat_create_zeros(1, 1);

        double px = (double)rand() / RAND_MAX;
        double py = (double)rand() / RAND_MAX;

        *mat_idx(x[i], 0, 0) = px;
        *mat_idx(x[i], 1, 0) = py;

        int inside = is_inside_triangle(px, py);
        if (inside) positive_count++;

        *mat_idx(y_true[i], 0, 0) = inside ? 1.0 : 0.0;
    }

    printf("Dataset: %d points (%d inside the triangle, %d outside)\n", num_data, positive_count, num_data - positive_count);

    // Architecture: 2 -> 16 -> 16 -> 1
    // (A bit deeper and wider to capture the non-linear boundaries of a triangle)
    int input_dim = 2;
    int layer_dims[] = {16, 16, 1};
    int num_layers = sizeof(layer_dims) / sizeof(layer_dims[0]);

    // USING LEAKY RELU for hidden layers, and APPROX SIGMOID for the output layer
    FFNN ffnn = ffnn_create(input_dim, num_layers, layer_dims, seed,
                            leaky_relu_mat,
                            leaky_relu_derivative,
                            approx_sigmoid_mat,
                            approx_sigmoid_derivative);

    int batch_size = 16;
    int num_epochs = 1000;
    dtype learning_rate = 0.05;

    printf("Training on Triangle Point Classification...\n");
    // Passing 0 for verbose so it doesn't spam standard output, we will print accuracy at the end
    ffnn_train(&ffnn, num_data, x, y_true, num_epochs, learning_rate, batch_size, 0);

    // Test on some manually picked specific points
    printf("\nTest Results (Expected vs Predicted):\n");
    double test_pts[][2] = {
        {0.5, 0.4},  // Dead center, inside
        {0.5, 0.9},  // Directly above top vertex, outside
        {0.1, 0.1},  // Bottom left corner, outside
        {0.5, 0.25}, // Near bottom edge, inside
        {0.9, 0.5}   // Far right side, outside
    };
    
    for (int i = 0; i < 5; i++) {
        Matrix test_x = mat_create_zeros(2, 1);
        *mat_idx(test_x, 0, 0) = test_pts[i][0];
        *mat_idx(test_x, 1, 0) = test_pts[i][1];
        
        ffnn_forward(&ffnn, test_x);
        double pred = *mat_idx(ffnn.layers[ffnn.num_layers - 1].activations, 0, 0);
        int expected = is_inside_triangle(test_pts[i][0], test_pts[i][1]);
        
        printf("Point (%.2f, %.2f) -> Expected: %d | Predicted probability: %.4f\n", 
               test_pts[i][0], test_pts[i][1], expected, pred);
        
        mat_free(&test_x);
    }

    // Measure overall accuracy on the training set
    int correct = 0;
    for (int i=0; i<num_data; i++) {
        ffnn_forward(&ffnn, x[i]);
        double pred = *mat_idx(ffnn.layers[ffnn.num_layers - 1].activations, 0, 0);
        double act = *mat_idx(y_true[i], 0, 0);
        
        // Classification threshold of 0.5
        if ((pred >= 0.5 && act == 1.0) || (pred < 0.5 && act == 0.0)) {
            correct++;
        }
    }
    printf("\nFinal Accuracy on 1000 points: %.2f%%\n", 100.0 * correct / num_data);

    // Memory Cleanup
    ffnn_free(&ffnn);
    for (int i = 0; i < num_data; i++) {
        mat_free(&x[i]);
        mat_free(&y_true[i]);
    }
    free(x);
    free(y_true);

    return EXIT_SUCCESS;
}
