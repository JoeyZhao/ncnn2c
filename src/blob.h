#ifndef NCNN_BLOB_H
#define NCNN_BLOB_H

#include <string.h>
#include <vector.h>
#include "platform.h"

typedef struct _Blob {
#if NCNN_STRING
    // blob name
    char name[257];
#endif // NCNN_STRING
    // layer index which produce this blob as output
    int producer;
    // layer index which need this blob as input vector int
    vector *consumers; // int
} Blob;
void Blob_init(void* pbb);
void Blob_deinit(void* pbb);
#endif // NCNN_BLOB_H
