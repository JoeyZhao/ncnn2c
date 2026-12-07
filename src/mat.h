// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2017 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#ifndef NCNN_MAT_H
#define NCNN_MAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if __ARM_NEON
#include <arm_neon.h>
#endif
#include "allocator.h"
#include "fp_utils.h"
#include "option.h"
#include "platform.h"

#if NCNN_PIXEL
#if __ANDROID_API__ >= 9
#include <android/bitmap.h>
#include <jni.h>
#endif // __ANDROID_API__ >= 9
#endif // NCNN_PIXEL

#if NCNN_PIXEL
enum {
    PIXEL_CONVERT_SHIFT = 16,
    PIXEL_FORMAT_MASK = 0x0000ffff,
    PIXEL_CONVERT_MASK = 0xffff0000,

    PIXEL_RGB = 1,
    PIXEL_BGR = 2,
    PIXEL_GRAY = 3,
    PIXEL_RGBA = 4,

    PIXEL_RGB2BGR = PIXEL_RGB | (PIXEL_BGR << PIXEL_CONVERT_SHIFT),
    PIXEL_RGB2GRAY = PIXEL_RGB | (PIXEL_GRAY << PIXEL_CONVERT_SHIFT),
    PIXEL_RGB2RGBA = PIXEL_RGB | (PIXEL_RGBA << PIXEL_CONVERT_SHIFT),

    PIXEL_BGR2RGB = PIXEL_BGR | (PIXEL_RGB << PIXEL_CONVERT_SHIFT),
    PIXEL_BGR2GRAY = PIXEL_BGR | (PIXEL_GRAY << PIXEL_CONVERT_SHIFT),
    PIXEL_BGR2RGBA = PIXEL_BGR | (PIXEL_RGBA << PIXEL_CONVERT_SHIFT),

    PIXEL_GRAY2RGB = PIXEL_GRAY | (PIXEL_RGB << PIXEL_CONVERT_SHIFT),
    PIXEL_GRAY2BGR = PIXEL_GRAY | (PIXEL_BGR << PIXEL_CONVERT_SHIFT),
    PIXEL_GRAY2RGBA = PIXEL_GRAY | (PIXEL_RGBA << PIXEL_CONVERT_SHIFT),

    PIXEL_RGBA2RGB = PIXEL_RGBA | (PIXEL_RGB << PIXEL_CONVERT_SHIFT),
    PIXEL_RGBA2BGR = PIXEL_RGBA | (PIXEL_BGR << PIXEL_CONVERT_SHIFT),
    PIXEL_RGBA2GRAY = PIXEL_RGBA | (PIXEL_GRAY << PIXEL_CONVERT_SHIFT),
};
#endif

// the three dimension matrix
typedef struct {
    // pointer to the data
    void *data;

    // pointer to the reference counter
    // when points to user-allocated data, the pointer is NULL
    int *refcount;

    // element size in bytes
    // 4 = float32/int32
    // 2 = float16
    // 1 = int8/uint8
    // 0 = empty
    size_t elemsize;

    // packed count inside element
    // c/1-h-w-1  h/1-w-1  w/1-1  scalar
    // c/4-h-w-4  h/4-w-4  w/4-4  sse/neon
    // c/8-h-w-8  h/8-w-8  w/8-8  avx/fp16
    int elempack;

    // the allocator
    Allocator *allocator;

    // the dimensionality
    int dims;

    int w;
    int h;
    int c;
    size_t cstep;
} Mat;

// misc function
#if NCNN_PIXEL
// convert yuv420sp(nv21) to rgb, the fast approximate version
void yuv420sp2rgb(const unsigned char *yuv420sp, int w, int h, unsigned char *rgb);
// image pixel bilinear resize
void resize_bilinear_c1(const unsigned char *src, int srcw, int srch, unsigned char *dst, int w, int h);
void resize_bilinear_c2(const unsigned char *src, int srcw, int srch, unsigned char *dst, int w, int h);
void resize_bilinear_c3(const unsigned char *src, int srcw, int srch, unsigned char *dst, int w, int h);
void resize_bilinear_c4(const unsigned char *src, int srcw, int srch, unsigned char *dst, int w, int h);
// image pixel bilinear resize, convenient wrapper for yuv420sp(nv21)
void resize_bilinear_yuv420sp(const unsigned char *src, int srcw, int srch, unsigned char *dst, int w, int h);
#endif // NCNN_PIXEL

// mat process
enum {
    BORDER_CONSTANT = 0,
    BORDER_REPLICATE = 1,
};
void copy_make_border(const Mat *src, Mat *dst, int top, int bottom, int left, int right, int type, float v,
                      const Option *opt);
void copy_cut_border(const Mat *src, Mat *dst, int top, int bottom, int left, int right, const Option *opt);
void resize_bilinear(const Mat *src, Mat *dst, int w, int h, Option *opt);
void resize_bicubic(const Mat *src, Mat *dst, int w, int h, Option *opt);
// void convert_packing(const Mat *src, Mat *dst, int elempack, Option *opt);
void cast_float32_to_float16(const Mat *src, Mat *dst, Option *opt);
void cast_float16_to_float32(const Mat *src, Mat *dst, Option *opt);

void Mat_addref(const Mat *m);
size_t Mat_total(const Mat *m);
bool Mat_empty(const Mat *m);
void Mat_release(Mat *m);
void Mat_vec_create(Mat *m, int _w, size_t _elemsize, Allocator *_allocator);
void Mat_image_create(Mat *m, int _w, int _h, size_t _elemsize, Allocator *_allocator);
void Mat_dim_create(Mat *m, int _w, int _h, int _c, size_t _elemsize, Allocator *_allocator);
void Mat_packed_vec_create(Mat *m, int _w, size_t _elemsize, int _elempack, Allocator *_allocator);
void Mat_packed_image_create(Mat *m, int _w, int _h, size_t _elemsize, int _elempack, Allocator *_allocator);
void Mat_packed_dim_create(Mat *m, int _w, int _h, int _c, size_t _elemsize, int _elempack, Allocator *_allocator);

Mat Mat_default_init();
Mat Mat_vec_init(int _w, size_t _elemsize, Allocator *_allocator);
Mat Mat_image_init(int _w, int _h, size_t _elemsize, Allocator *_allocator);
Mat Mat_dim_init(int _w, int _h, int _c, size_t _elemsize, Allocator *_allocator);
Mat Mat_packed_vec_init(int _w, size_t _elemsize, int _elempack, Allocator *_allocator);
Mat Mat_packed_image_init(int _w, int _h, size_t _elemsize, int _elempack, Allocator *_allocator);
Mat Mat_packed_dim_init(int _w, int _h, int _c, size_t _elemsize, int _elempack, Allocator *_allocator);
Mat Mat_copy_init(const Mat *mat);
Mat Mat_external_vec_init(int _w, void *_data, size_t _elemsize, Allocator *_allocator);
Mat Mat_external_image_init(int _w, int _h, void *_data, size_t _elemsize, Allocator *_allocator);
Mat Mat_external_dim_init(int _w, int _h, int _c, void *_data, size_t _elemsize, Allocator *_allocator);
Mat Mat_external_packed_vec_init(int _w, void *_data, size_t _elemsize, int _elempack, Allocator *_allocator);
Mat Mat_external_packed_image_init(int _w, int _h, void *_data, size_t _elemsize, int _elempack, Allocator *_allocator);
Mat Mat_external_packed_dim_init(int _w, int _h, int _c, void *_data, size_t _elemsize, int _elempack, Allocator *_allocator);

void Mat_init(void *ptr);
void Mat_deinit(void *m);
Mat *Mat_assignment(Mat *left, const Mat *right);
void Mat_fill_by_float(Mat *m, float _v);
void Mat_fill_by_int(Mat *m, int _v);
#if __ARM_NEON
void Mat_fill_by_float_neon(Mat *m, float32x4_t _v);
#endif // __ARM_NEON
Mat Mat_clone(const Mat *src, Allocator *allocator);
Mat Mat_vec_reshape(const Mat *src, int _w, Allocator *_allocator);
Mat Mat_image_reshape(const Mat *src, int _w, int _h, Allocator *_allocator);
Mat Mat_dim_reshape(const Mat *src, int _w, int _h, int _c, Allocator *_allocator);
Mat Mat_channel(const Mat *m, int _c);
float *Mat_row(const Mat *m, int y);
Mat Mat_channel_range(const Mat *m, int _c, int channels);
Mat Mat_row_range(const Mat *m, int y, int rows);
Mat Mat_range(const Mat *m, int x, int n);
void Mat_substract_mean_normalize(Mat *m, const float *mean_vals, const float *norm_vals);
Mat Mat_from_float16(const unsigned short *data, int size);

#endif // NCNN_MAT_H
