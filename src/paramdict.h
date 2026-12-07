#ifndef NCNN_PARAMDICT_H
#define NCNN_PARAMDICT_H

#include "mat.h"
#include "platform.h"
#include <stdio.h>

// at most 32 parameters
#define NCNN_MAX_PARAM_COUNT 32

typedef struct _ParamDict {
    struct {
        int loaded;
        union {
            int i;
            float f;
        };
        Mat v;
    } params[NCNN_MAX_PARAM_COUNT];
} ParamDict;

void ParamDict_init(ParamDict *pct);

// get int
int ParamDict_get_int(const ParamDict *pct, int id, int def);
// get float
float ParamDict_get_float(const ParamDict *pct, int id, float def);
// get array
Mat ParamDict_get_mat(const ParamDict *pct, int id, const Mat *def);

// set int
void ParamDict_set_int(ParamDict *pct, int id, int i);
// set float
void ParamDict_set_float(ParamDict *pct, int id, float f);
// set array
void ParamDict_set_mat(ParamDict *pct, int id, const Mat *v);

void ParamDict_clear(ParamDict *pct);

#if NCNN_STDIO
#if NCNN_STRING
int ParamDict_load_param_from_file(ParamDict *pct, FILE *fp);
int ParamDict_load_param_mem(ParamDict *pct, const char *mem);
#endif // NCNN_STRING
int ParamDict_load_param_bin(ParamDict *pct, FILE *fp);
#endif // NCNN_STDIO
int ParamDict_load_param(ParamDict *pct, const unsigned char *mem);

#endif // NCNN_PARAMDICT_H
