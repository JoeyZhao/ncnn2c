#ifndef NCNN_MODELBIN_H
#define NCNN_MODELBIN_H

#include "mat.h"
#include "platform.h"
#include <stdio.h>

typedef struct _ModelBin {
    void (*ModelBin_deinit)();
    // element type
    // 0 = auto
    // 1 = float32
    // 2 = float16
    // 3 = int8
    // load vec
    Mat (*vec_load)(struct _ModelBin *mb, int w, int type);
    // load image
    // Mat (*image_load)(int w, int h, int type);     // under code implement
    // load dim
    // Mat (*dim_load)(int w, int h, int c, int type);    // under code implement
} ModelBin;

Mat ModelBin_image_load(ModelBin *mb, int w, int h, int type);

Mat ModelBin_dim_load(ModelBin *mb, int w, int h, int c, int type);

#if NCNN_STDIO
typedef struct _ModelBinFromStdio {
    ModelBin modelbin;
    // construct from weight blob array
    FILE *binfp;
} ModelBinFromStdio;
ModelBinFromStdio ModelBinFromStdio_init(FILE *binfp);
#endif // NCNN_STDIO

typedef struct _ModelBinFromMemory {
    ModelBin modelbin;
    // ModelBinFromMemory(const unsigned char*& mem);
    const unsigned char *mem;
} ModelBinFromMemory;
ModelBinFromMemory ModelBinFromMemory_init(const unsigned char *mem);

typedef struct _ModelBinFromMatArray {
    ModelBin modelbin;
    // construct from weight blob array
    const Mat *weights;
} ModelBinFromMatArray;
ModelBinFromMatArray ModelBinFromMatArray_init(const Mat *weights);

#endif // NCNN_MODELBIN_H
