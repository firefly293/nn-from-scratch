#include <stdio.h>
#include <stdlib.h>

#include "../../../include/linalg.h"
#include "../../../include/nn/activation.h"

dtype relu(dtype x) {
    return x > 0 ? x : 0;
}
