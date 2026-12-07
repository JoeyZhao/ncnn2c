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

#include "mat.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON
#include <math.h>

#include "layer.h"
#include "layer_type.h"


void Mat_addref(const Mat *m) {
    if (m->refcount)
        NCNN_XADD(m->refcount, 1);
}

size_t Mat_total(const Mat *m) {
    return m->cstep * m->c;
}

bool Mat_empty(const Mat *m) {
    return m->data == 0 || Mat_total(m) == 0;
}

void Mat_release(Mat *m) {
    // if (m == NULL) return;
    if (m->refcount && NCNN_XADD(m->refcount, -1) == 1) {
        if (m->allocator)
            m->allocator->fastFree(m->data);
        else
            fastFree(m->data);
    }
    m->data = 0;
    m->elemsize = 0;
    m->elempack = 0;
    m->dims = 0;
    m->w = 0;
    m->h = 0;
    m->c = 0;
    m->cstep = 0;
    m->refcount = 0;
}

void Mat_vec_create(Mat *m, int _w, size_t _elemsize, Allocator *_allocator) {
    if (m->dims == 1 && m->w == _w && m->elemsize == _elemsize && m->elempack == 1 && m->allocator == _allocator)
        return;

    Mat_release(m);

    m->elemsize = _elemsize;
    m->elempack = 1;
    m->allocator = _allocator;
    m->dims = 1;
    m->w = _w;
    m->h = 1;
    m->c = 1;
    m->cstep = m->w;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

void Mat_image_create(Mat *m, int _w, int _h, size_t _elemsize, Allocator *_allocator) {
    if (m->dims == 2 && m->w == _w && m->h == _h && m->elemsize == _elemsize && m->elempack == 1 &&
        m->allocator == _allocator)
        return;
    Mat_release(m);
    m->elemsize = _elemsize;
    m->elempack = 1;
    m->allocator = _allocator;
    m->dims = 2;
    m->w = _w;
    m->h = _h;
    m->c = 1;
    m->cstep = m->w * m->h;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

void Mat_dim_create(Mat *m, int _w, int _h, int _c, size_t _elemsize, Allocator *_allocator) {
    if (m->dims == 3 && m->w == _w && m->h == _h && m->c == _c && m->elemsize == _elemsize && m->elempack == 1 &&
        m->allocator == _allocator)
        return;

    Mat_release(m);

    m->elemsize = _elemsize;
    m->elempack = 1;
    m->allocator = _allocator;
    m->dims = 3;
    m->w = _w;
    m->h = _h;
    m->c = _c;
    m->cstep = alignSize(m->w * m->h * m->elemsize, 16) / m->elemsize;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

void Mat_packed_vec_create(Mat *m, int _w, size_t _elemsize, int _elempack, Allocator *_allocator) {
    if (m->dims == 1 && m->w == _w && m->elemsize == _elemsize && m->elempack == _elempack &&
        m->allocator == _allocator)
        return;

    Mat_release(m);

    m->elemsize = _elemsize;
    m->elempack = _elempack;
    m->allocator = _allocator;
    m->dims = 1;
    m->w = _w;
    m->h = 1;
    m->c = 1;

    m->cstep = m->w;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

void Mat_packed_image_create(Mat *m, int _w, int _h, size_t _elemsize, int _elempack, Allocator *_allocator) {
    if (m->dims == 2 && m->w == _w && m->h == _h && m->elemsize == _elemsize && m->elempack == _elempack &&
        m->allocator == _allocator)
        return;

    Mat_release(m);

    m->elemsize = _elemsize;
    m->elempack = _elempack;
    m->allocator = _allocator;
    m->dims = 2;
    m->w = _w;
    m->h = _h;
    m->c = 1;
    m->cstep = m->w * m->h;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

void Mat_packed_dim_create(Mat *m, int _w, int _h, int _c, size_t _elemsize, int _elempack, Allocator *_allocator) {
    if (m->dims == 3 && m->w == _w && m->h == _h && m->c == _c && m->elemsize == _elemsize &&
        m->elempack == _elempack && m->allocator == _allocator)
        return;

    Mat_release(m);

    m->elemsize = _elemsize;
    m->elempack = _elempack;
    m->allocator = _allocator;
    m->dims = 3;
    m->w = _w;
    m->h = _h;
    m->c = _c;

    m->cstep = alignSize(m->w * m->h * m->elemsize, 16) / m->elemsize;

    if (Mat_total(m) > 0) {
        size_t totalsize = alignSize(Mat_total(m) * m->elemsize, 4);
        if (m->allocator)
            m->data = m->allocator->fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        else
            m->data = fastMalloc(totalsize + (int)sizeof(*(m->refcount)));
        m->refcount = (int *)(((unsigned char *)m->data) + totalsize);
        *(m->refcount) = 1;
    }
}

Mat Mat_default_init() {
    Mat m;
    m.data = 0;
    m.refcount = 0;
    m.elemsize = 0;
    m.elempack = 0;
    m.allocator = 0;
    m.dims = 0;
    m.w = 0;
    m.h = 0;
    m.c = 0;
    m.cstep = 0;
    return m;
}

Mat Mat_vec_init(int _w, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_vec_create(&m, _w, _elemsize, _allocator);
    return m;
}

Mat Mat_image_init(int _w, int _h, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_image_create(&m, _w, _h, _elemsize, _allocator);
    return m;
}

Mat Mat_dim_init(int _w, int _h, int _c, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_dim_create(&m, _w, _h, _c, _elemsize, _allocator);
    return m;
}

Mat Mat_packed_vec_init(int _w, size_t _elemsize, int _elempack, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_packed_vec_create(&m, _w, _elemsize, _elempack, _allocator);
    return m;
}

Mat Mat_packed_image_init(int _w, int _h, size_t _elemsize, int _elempack, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_packed_image_create(&m, _w, _h, _elemsize, _elempack, _allocator);
    return m;
}

Mat Mat_packed_dim_init(int _w, int _h, int _c, size_t _elemsize, int _elempack, Allocator *_allocator) {
    Mat m = Mat_default_init();
    Mat_packed_dim_create(&m, _w, _h, _c, _elemsize, _elempack, _allocator);
    return m;
}

Mat Mat_copy_init(const Mat *mat) {
    Mat m = Mat_default_init();
    m.data = mat->data;
    m.refcount = mat->refcount;
    m.elemsize = mat->elemsize;
    m.elempack = mat->elempack;
    m.allocator = mat->allocator;
    m.dims = mat->dims;
    m.w = mat->w;
    m.h = mat->h;
    m.c = mat->c;
    m.cstep = mat->cstep;
    if (m.refcount)
        NCNN_XADD(m.refcount, 1);
    return m;
}

Mat Mat_external_vec_init(int _w, void *_data, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = 1;
    m.allocator = _allocator;
    m.dims = 1;
    m.w = _w;
    m.h = 1;
    m.c = 1;
    m.cstep = m.w;
    return m;
}

Mat Mat_external_image_init(int _w, int _h, void *_data, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = 1;
    m.allocator = _allocator;
    m.dims = 2;
    m.w = _w;
    m.h = _h;
    m.c = 1;
    m.cstep = m.w * m.h;
    return m;
}

Mat Mat_external_dim_init(int _w, int _h, int _c, void *_data, size_t _elemsize, Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = 1;
    m.allocator = _allocator;
    m.dims = 3;
    m.w = _w;
    m.h = _h;
    m.c = _c;
    m.cstep = alignSize(m.w * m.h * m.elemsize, 16) / m.elemsize;
    return m;
}

Mat Mat_external_packed_vec_init(int _w, void *_data, size_t _elemsize, int _elempack, Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = _elempack;
    m.allocator = _allocator;
    m.dims = 1;
    m.w = _w;
    m.h = 1;
    m.c = 1;
    m.cstep = m.w;
    return m;
}

Mat Mat_external_packed_image_init(int _w, int _h, void *_data, size_t _elemsize, int _elempack,
                                   Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = _elempack;
    m.allocator = _allocator;
    m.dims = 2;
    m.w = _w;
    m.h = _h;
    m.c = 1;
    m.cstep = m.w * m.h;
    return m;
}

Mat Mat_external_packed_dim_init(int _w, int _h, int _c, void *_data, size_t _elemsize, int _elempack,
                                 Allocator *_allocator) {
    Mat m = Mat_default_init();
    m.data = _data;
    m.refcount = 0;
    m.elemsize = _elemsize;
    m.elempack = _elempack;
    m.allocator = _allocator;
    m.dims = 3;
    m.w = _w;
    m.h = _h;
    m.c = _c;
    m.cstep = alignSize(m.w * m.h * m.elemsize, 16) / m.elemsize;
    return m;
}

void Mat_init(void *ptr) {
    Mat *m = (Mat*)ptr;
    m->data = 0;
    m->refcount = 0;
    m->elemsize = 0;
    m->elempack = 0;
    m->allocator = 0;
    m->dims = 0;
    m->w = 0;
    m->h = 0;
    m->c = 0;
    m->cstep = 0;
}

void Mat_deinit(void *m) {
    Mat_release((Mat*)m);
}

Mat *Mat_assignment(Mat *left, const Mat *right) {
    if (left == right)
        return left;

    if (right->refcount)
        NCNN_XADD(right->refcount, 1);

    Mat_release(left);
    left->data = right->data;
    left->refcount = right->refcount;
    left->elemsize = right->elemsize;
    left->elempack = right->elempack;
    left->allocator = right->allocator;
    left->dims = right->dims;
    left->w = right->w;
    left->h = right->h;
    left->c = right->c;
    left->cstep = right->cstep;
    return left;
}

void Mat_fill_by_float(Mat *m, float _v) {
    int size = (int)Mat_total(m);
    float *ptr = (float *)m->data;

#if __ARM_NEON
    int nn = size >> 2;
    int remain = size - (nn << 2);
#else
    int remain = size;
#endif // __ARM_NEON

#if __ARM_NEON
    float32x4_t _c = vdupq_n_f32(_v);
#if __aarch64__
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "subs       %w0, %w0, #1        \n"
                     "st1        {%4.4s}, [%1], #16  \n"
                     "bne        0b                  \n"
                     : "=r"(nn), // %0
                       "=r"(ptr) // %1
                     : "0"(nn), "1"(ptr),
                       "w"(_c) // %4
                     : "cc", "memory");
    }
#else
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "subs       %0, #1              \n"
                     "vst1.f32   {%e4-%f4}, [%1 :128]!\n"
                     "bne        0b                  \n"
                     : "=r"(nn), // %0
                       "=r"(ptr) // %1
                     : "0"(nn), "1"(ptr),
                       "w"(_c) // %4
                     : "cc", "memory");
    }
#endif // __aarch64__
#endif // __ARM_NEON
    for (; remain > 0; remain--) {
        *ptr++ = _v;
    }
}

void Mat_fill_by_int(Mat *m, int _v) {
    int size = (int)Mat_total(m);
    int *ptr = (int *)m->data;

#if __ARM_NEON
    int nn = size >> 2;
    int remain = size - (nn << 2);
#else
    int remain = size;
#endif // __ARM_NEON

#if __ARM_NEON
    int32x4_t _c = vdupq_n_s32(_v);
#if __aarch64__
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "subs       %w0, %w0, #1        \n"
                     "st1        {%4.4s}, [%1], #16  \n"
                     "bne        0b                  \n"
                     : "=r"(nn), // %0
                       "=r"(ptr) // %1
                     : "0"(nn), "1"(ptr),
                       "w"(_c) // %4
                     : "cc", "memory");
    }
#else
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "subs       %0, #1              \n"
                     "vst1.s32   {%e4-%f4}, [%1 :128]!\n"
                     "bne        0b                  \n"
                     : "=r"(nn), // %0
                       "=r"(ptr) // %1
                     : "0"(nn), "1"(ptr),
                       "w"(_c) // %4
                     : "cc", "memory");
    }
#endif // __aarch64__
#endif // __ARM_NEON
    for (; remain > 0; remain--) {
        *ptr++ = _v;
    }
}

#if __ARM_NEON
void Mat_fill_by_float_neon(Mat *m, float32x4_t _v) {
    int size = Mat_total(m);
    float *ptr = (float *)m->data;
    for (int i = 0; i < size; i++) {
        vst1q_f32(ptr, _v);
        ptr += 4;
    }
}
#endif // __ARM_NEON

// template <typename T>
// inline void Mat::fill(T _v)
// {
//     int size = m->Mat_total(m);
//     T* ptr = (T*)data;
//     for (int i=0; i<size; i++)
//     {
//         ptr[i] = _v;
//     }
// }

Mat Mat_clone(const Mat *src, Allocator *allocator) {
    if (Mat_empty(src)) {
        return Mat_default_init();
    }

    Mat m = Mat_default_init();
    if (src->dims == 1)
        Mat_packed_vec_create(&m, src->w, src->elemsize, src->elempack, src->allocator);
    else if (src->dims == 2)
        Mat_packed_image_create(&m, src->w, src->h, src->elemsize, src->elempack, src->allocator);
    else if (src->dims == 3)
        Mat_packed_dim_create(&m, src->w, src->h, src->c, src->elemsize, src->elempack, src->allocator);

    if (Mat_total(src) > 0) {
        memcpy(m.data, src->data, Mat_total(src) * src->elemsize);
    }

    return m;
}

Mat Mat_vec_reshape(const Mat *src, int _w, Allocator *_allocator) {
    if (src->w * src->h * src->c != _w)
        return Mat_default_init();

    if (src->dims == 3 && src->cstep != (size_t)src->w * src->h) {
        Mat m = Mat_default_init();
        Mat_packed_vec_create(&m, _w, src->elemsize, src->elempack, _allocator);

        // flatten
        for (int i = 0; i < src->c; i++) {
            const void *ptr = (unsigned char *)src->data + i * src->cstep * src->elemsize;
            void *mptr = (unsigned char *)m.data + i * src->w * src->h * src->elemsize;
            memcpy(mptr, ptr, src->w * src->h * src->elemsize);
        }

        return m;
    }

    Mat m = Mat_default_init();
    Mat_assignment(&m, src);
    m.dims = 1;
    m.w = _w;
    m.h = 1;
    m.c = 1;
    m.cstep = _w;
    return m;
}

Mat Mat_image_reshape(const Mat *src, int _w, int _h, Allocator *_allocator) {
    if (src->w * src->h * src->c != _w * _h)
        return Mat_default_init();

    if (src->dims == 3 && src->cstep != (size_t)src->w * src->h) {
        Mat m = Mat_default_init();
        Mat_packed_image_create(&m, _w, _h, src->elemsize, src->elempack, _allocator);

        // flatten
        for (int i = 0; i < src->c; i++) {
            const void *ptr = (unsigned char *)src->data + i * src->cstep * src->elemsize;
            void *mptr = (unsigned char *)m.data + i * src->w * src->h * src->elemsize;
            memcpy(mptr, ptr, src->w * src->h * src->elemsize);
        }

        return m;
    }

    Mat m = Mat_default_init();
    Mat_assignment(&m, src);
    m.dims = 2;
    m.w = _w;
    m.h = _h;
    m.c = 1;
    m.cstep = _w * _h;
    return m;
}

// TODO: please review below function
Mat Mat_dim_reshape(const Mat *src, int _w, int _h, int _c, Allocator *_allocator) {
    if (src->w * src->h * src->c != _w * _h * _c)
        return Mat_default_init();

    if (src->dims < 3) {
        if ((size_t)_w * _h != alignSize(_w * _h * src->elemsize, 16) / src->elemsize) {
            Mat m = Mat_default_init();
            Mat_packed_dim_create(&m, _w, _h, _c, src->elemsize, src->elempack, _allocator);

            // align channel
            for (int i = 0; i < _c; i++) {
                const void *ptr = (unsigned char *)src->data + i * _w * _h * src->elemsize;
                void *mptr = (unsigned char *)m.data + i * m.cstep * m.elemsize;
                memcpy(mptr, ptr, _w * _h * src->elemsize);
            }

            return m;
        }
    } else if (src->c != _c) {
        // flatten and then align
        Mat tmp = Mat_vec_reshape(src, _w * _h * _c, _allocator);
        return Mat_dim_reshape(&tmp, _w, _h, _c, _allocator);
    }

    Mat m = Mat_default_init();
    Mat_assignment(&m, src);
    m.dims = 3;
    m.w = _w;
    m.h = _h;
    m.c = _c;
    m.cstep = alignSize(_w * _h * src->elemsize, 16) / src->elemsize;
    return m;
}

Mat Mat_channel(const Mat *m, int _c) {
    return Mat_external_packed_image_init(m->w, m->h, (unsigned char *)m->data + m->cstep * _c * m->elemsize,
                                          m->elemsize, m->elempack, m->allocator);
}

float *Mat_row(const Mat *m, int y) {
    return (float *)((unsigned char *)m->data + m->w * y * m->elemsize);
}

Mat Mat_channel_range(const Mat *m, int _c, int channels) {
    return Mat_external_packed_dim_init(m->w, m->h, channels, (unsigned char *)m->data + m->cstep * _c * m->elemsize,
                                        m->elemsize, m->elempack, m->allocator);
}

Mat Mat_row_range(const Mat *m, int y, int rows) {
    return Mat_external_packed_image_init(m->w, rows, (unsigned char *)m->data + m->w * y * m->elemsize, m->elemsize,
                                          m->elempack, m->allocator);
}

Mat Mat_range(const Mat *m, int x, int n) {
    return Mat_external_packed_vec_init(n, (unsigned char *)m->data + x * m->elemsize, m->elemsize, m->elempack,
                                        m->allocator);
}

void Mat_substract_mean_normalize(Mat *m, const float *mean_vals, const float *norm_vals) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Layer *op;

    if (mean_vals && !norm_vals) {
        // substract mean only
        op = create_layer(LayerType_Bias);

        ParamDict pd;
        ParamDict_init(&pd);
        // pd.set(0, c);
        ParamDict_set_int(&pd, 0, m->c);

        op->load_param(op, &pd);

        Mat weights[1];
        weights[0] = Mat_vec_init(m->c, 4U, 0);
        for (int q = 0; q < m->c; q++) {
            ((float *)(weights[0].data))[q] = -mean_vals[q];
        }

        // op->load_model(ModelBinFromMatArray(weights));
        ModelBinFromMatArray modelBin = ModelBinFromMatArray_init(weights);
        op->load_model(op, (const ModelBin *)&modelBin);
    } else if (!mean_vals && norm_vals) {
        // normalize only
        op = create_layer(LayerType_Scale);

        ParamDict pd;
        ParamDict_init(&pd);
        // pd.set(0, c);
        ParamDict_set_int(&pd, 0, m->c);

        op->load_param(op, &pd);

        Mat weights[1];
        weights[0] = Mat_vec_init(m->c, 4U, 0);
        for (int q = 0; q < m->c; q++) {
            ((float *)(weights[0].data))[q] = norm_vals[q];
        }

        // op->load_model(ModelBinFromMatArray(weights));
        ModelBinFromMatArray modelBin = ModelBinFromMatArray_init(weights);
        op->load_model(op, (const ModelBin *)&modelBin);
    } else if (mean_vals && norm_vals) {
        // substract mean and normalize
        op = create_layer(LayerType_Scale);

        ParamDict pd;
        ParamDict_init(&pd);
        // pd.set(0, c);
        ParamDict_set_int(&pd, 0, m->c);
        // pd.set(1, 1);
        ParamDict_set_int(&pd, 1, 1);

        op->load_param(op, &pd);

        Mat weights[2];
        weights[0] = Mat_vec_init(m->c, 4U, 0);
        weights[1] = Mat_vec_init(m->c, 4U, 0);
        for (int q = 0; q < m->c; q++) {
            ((float *)(weights[0].data))[q] = norm_vals[q];
            ((float *)(weights[1].data))[q] = -mean_vals[q] * norm_vals[q];
        }

        // op->load_model(ModelBinFromMatArray(weights));
        ModelBinFromMatArray modelBin = ModelBinFromMatArray_init(weights);
        op->load_model(op, (const ModelBin *)&modelBin);
    } else // if (!mean_vals && !norm_vals)
    {
        return;
    }

    Option opt = Option_init();
    op->forward_inplace_mat(op, m, &opt);
    free(op);
}

// convert half precision floating point to float
static float half2float(unsigned short value) {
    // 1 : 5 : 10
    unsigned short sign = (value & 0x8000) >> 15;
    unsigned short exponent = (value & 0x7c00) >> 10;
    unsigned short significand = value & 0x03FF;

    //     fprintf(stderr, "%d %d %d\n", sign, exponent, significand);

    // 1 : 8 : 23
    union {
        unsigned int u;
        float f;
    } tmp;
    if (exponent == 0) {
        if (significand == 0) {
            // zero
            tmp.u = (sign << 31);
        } else {
            // denormal
            exponent = 0;
            // find non-zero bit
            while ((significand & 0x200) == 0) {
                significand <<= 1;
                exponent++;
            }
            significand <<= 1;
            significand &= 0x3FF;
            tmp.u = (sign << 31) | ((-exponent + (-15 + 127)) << 23) | (significand << 13);
        }
    } else if (exponent == 0x1F) {
        // infinity or NaN
        tmp.u = (sign << 31) | (0xFF << 23) | (significand << 13);
    } else {
        // normalized
        tmp.u = (sign << 31) | ((exponent + (-15 + 127)) << 23) | (significand << 13);
    }

    return tmp.f;
}

Mat Mat_from_float16(const unsigned short *data, int size) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Mat m = Mat_default_init();
    Mat_vec_create(&m, size, 4U, 0);
    if (Mat_empty(&m))
        return m;

    float *ptr = (float *)m.data;

#if __ARM_NEON && (__ARM_FP & 2)
    int nn = cpu_support_arm_vfpv4() ? size >> 2 : 0;
    int remain = size - (nn << 2);
#else
    int remain = size;
#endif // __ARM_NEON

#if __ARM_NEON && (__ARM_FP & 2)
#if __aarch64__
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "ld1    {v0.4h}, [%1], #8       \n"
                     "fcvtl  v1.4s, v0.4h            \n"
                     "subs   %w0, %w0, #1            \n"
                     "st1    {v1.4s}, [%2], #16      \n"
                     "bne    0b                      \n"
                     : "=r"(nn),   // %0
                       "=r"(data), // %1
                       "=r"(ptr)   // %2
                     : "0"(nn), "1"(data), "2"(ptr)
                     : "cc", "memory", "v0", "v1");
    }
#else
    if (nn > 0) {
        asm volatile("0:                             \n"
                     "pld        [%1, #64]           \n"
                     "vld1.s16   {d0}, [%1 :64]!     \n"
                     "vcvt.f32.f16 q1, d0            \n"
                     "subs       %0, #1              \n"
                     "vst1.f32   {d2-d3}, [%2 :128]! \n"
                     "bne        0b                  \n"
                     : "=r"(nn),   // %0
                       "=r"(data), // %1
                       "=r"(ptr)   // %2
                     : "0"(nn), "1"(data), "2"(ptr)
                     : "cc", "memory", "q0", "q1");
    }
#endif // __aarch64__
#endif // __ARM_NEON
    for (; remain > 0; remain--) {
        *ptr = half2float(*data);

        data++;
        ptr++;
    }

    return m;
}

// void convert_packing(const Mat* src, Mat* dst, int _elempack, const Option* opt)
// {
//     Layer* packing = create_layer(LayerType_Packing);

//     ParamDict pd;
//     // pd.set(0, _elempack);
//     ParamDict_set_int(&pd, 0, _elempack);

//     // packing->load_param(pd);
//     packing->load_param(packing, &pd);

//     // packing->forward(src, dst, opt);
//     packing->forward_mat(packing, src, dst, opt);

//     free(packing);
// }

void copy_make_border(const Mat *src, Mat *dst, int top, int bottom, int left, int right, int type, float v,
                      const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Layer *padding = create_layer(LayerType_Padding);

    ParamDict pd;
    ParamDict_init(&pd);
    // pd.set(0, top);
    ParamDict_set_int(&pd, 0, top);
    // pd.set(1, bottom);
    ParamDict_set_int(&pd, 1, bottom);
    // pd.set(2, left);
    ParamDict_set_int(&pd, 2, left);
    // pd.set(3, right);
    ParamDict_set_int(&pd, 3, right);
    // pd.set(4, type);
    ParamDict_set_int(&pd, 4, type);
    // pd.set(5, v);
    ParamDict_set_float(&pd, 5, v);

    padding->load_param(padding, &pd);
    padding->forward_mat(padding, src, dst, opt);
	padding->Layer_release(padding);

    free(padding);
}

void copy_cut_border(const Mat *src, Mat *dst, int top, int bottom, int left, int right, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Layer *crop = create_layer(LayerType_Crop);

    ParamDict pd;
    ParamDict_init(&pd);
    // pd.set(0, left);
    ParamDict_set_int(&pd, 0, left);
    // pd.set(1, top);
    ParamDict_set_int(&pd, 1, top);
    // pd.set(2, 0);
    ParamDict_set_int(&pd, 2, 0);
    // pd.set(3, src.w - left - right);
    ParamDict_set_int(&pd, 3, src->w - left - right);
    // pd.set(4, src.h - top - bottom);
    ParamDict_set_int(&pd, 4, src->h - top - bottom);
    // pd.set(5, -233);
    ParamDict_set_int(&pd, 5, -233);

    crop->load_param(crop, &pd);
    crop->forward_mat(crop, src, dst, opt);
	crop->Layer_release(crop);
    free(crop);
}
