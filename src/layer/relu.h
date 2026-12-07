#ifndef LAYER_RELU_H
#define LAYER_RELU_H

#include "layer.h"

typedef struct _ReLU {
    Layer layer;
    float slope;
    int (*forward_inplace_int8)(struct _ReLU *rl, Mat *bottom_top_blob, const Option *opt);
} ReLU;
void ReLU_init(ReLU *rl);
void ReLU_deinit(Layer* ly);

#endif // LAYER_RELU_H
