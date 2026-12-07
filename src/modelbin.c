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

#include "modelbin.h"

#include "platform.h"
#include <stdio.h>
#include <string.h>
#include <vector.h>

// namespace ncnn {

// ModelBin::~ModelBin() {}

// Mat ModelBin::load(int w, int h, int type) const {
//   Mat m = load(w * h, type);
//   if (m.empty())
//     return m;

//   return m.reshape(w, h);
// }

// Mat *image_load(int w, int h, int type) {
//   Mat m = load(w * h, type);
//   if (m.empty())
//     return m;

//   return m.reshape(w, h);
// }

Mat ModelBin_image_load(ModelBin *mb, int w, int h, int type) {
    Mat m = mb->vec_load(mb, w * h, type);
    if (Mat_empty(&m))
        return m;

    return Mat_image_reshape(&m, w, h, 0);
}

// Mat ModelBin::load(int w, int h, int c, int type) const {
//   Mat m = load(w * h * c, type);
//   if (m.empty())
//     return m;

//   return m.reshape(w, h, c);
// }

Mat ModelBin_dim_load(ModelBin *mb, int w, int h, int c, int type) {
    Mat m = mb->vec_load(mb, w * h * c, type);
    if (Mat_empty(&m))
        return m;

    return Mat_dim_reshape(&m, w, h, c, 0);
}

#if NCNN_STDIO
static Mat ModelBinFromStdio_vec_load(ModelBin *mb, int w, int type) {
    ModelBinFromStdio *modelBinFromStdio = (ModelBinFromStdio *)mb;
    FILE *binfp = modelBinFromStdio->binfp;
    if (!binfp)
        return Mat_default_init();

    if (type == 0) {
        int nread;

        union {
            struct {
                unsigned char f0;
                unsigned char f1;
                unsigned char f2;
                unsigned char f3;
            };
            unsigned int tag;
        } flag_struct;

        nread = fread(&flag_struct, sizeof(flag_struct), 1, binfp);
        if (nread != 1) {
            fprintf(stderr, "ModelBin read flag_struct failed %d\n", nread);
            return Mat_default_init();
        }

        unsigned int flag = flag_struct.f0 + flag_struct.f1 + flag_struct.f2 + flag_struct.f3;

        if (flag_struct.tag == 0x01306B47) {
            // half-precision data
            int align_data_size = alignSize(w * sizeof(unsigned short), 4);
            unsigned short *float16_weights = (void *)malloc(align_data_size * sizeof(unsigned short));
            nread = fread(float16_weights, align_data_size, 1, binfp);
            if (nread != 1) {
                free(float16_weights);
                fprintf(stderr, "ModelBin read float16_weights failed %d\n", nread);
                return Mat_default_init();
            }
            free(float16_weights);
            return Mat_from_float16(float16_weights, w);
        } else if (flag_struct.tag == 0x000D4B38) {
            // int8 data
            int align_data_size = alignSize(w, 4);
            signed char *int8_weights = (void *)malloc(align_data_size * sizeof(signed char));
            nread = fread(int8_weights, align_data_size, 1, binfp);
            if (nread != 1) {
                free(int8_weights);
                fprintf(stderr, "ModelBin read int8_weights failed %d\n", nread);
                return Mat_default_init();
            }

            //      Mat m(w, (size_t)1u);
            //      if (m.empty())
            //          return m;

            Mat m = Mat_vec_init(w, (size_t)1u, 0);
            if (Mat_empty(&m)) {
                free(int8_weights);
                return m;
            }

            memcpy(m.data, int8_weights, w);
            free(int8_weights);
            return m;
        } else if (flag_struct.tag == 0x0002C056) {
            Mat m = Mat_vec_init(w, (size_t)4u, 0);
            if (Mat_empty(&m))
                return m;

            // raw data with extra scaling
            nread = fread(m.data, w * sizeof(float), 1, binfp);
            if (nread != 1) {
                fprintf(stderr, "ModelBin read weight_data failed %d\n", nread);
                return Mat_default_init();
            }

            return m;
        }

        Mat m = Mat_vec_init(w, (size_t)4u, 0);
        if (Mat_empty(&m))
            return m;

        if (flag != 0) {
            // quantized data
            float quantization_value[256];
            nread = fread(quantization_value, 256 * sizeof(float), 1, binfp);
            if (nread != 1) {
                fprintf(stderr, "ModelBin read quantization_value failed %d\n", nread);
                return Mat_default_init();
            }

            int align_weight_data_size = alignSize(w * sizeof(unsigned char), 4);
            signed char *index_array = (void *)malloc(align_weight_data_size * sizeof(signed char));
            nread = fread(index_array, align_weight_data_size, 1, binfp);
            if (nread != 1) {
                free(index_array);
                fprintf(stderr, "ModelBin read index_array failed %d\n", nread);
                return Mat_default_init();
            }

            float *ptr = m.data;
            for (int i = 0; i < w; i++) {
                ptr[i] = quantization_value[index_array[i]];
            }
            free(index_array);
        } else if (flag_struct.f0 == 0) {
            // raw data
            nread = fread(m.data, w * sizeof(float), 1, binfp);
            if (nread != 1) {
                fprintf(stderr, "ModelBin read weight_data failed %d\n", nread);
                return Mat_default_init();
            }
        }

        return m;
    } else if (type == 1) {
        Mat m = Mat_vec_init(w, (size_t)4u, 0);
        if (Mat_empty(&m))
            return m;

        // raw data
        int nread = fread(m.data, w * sizeof(float), 1, binfp);
        if (nread != 1) {
            fprintf(stderr, "ModelBin read weight_data failed %d\n", nread);
            return Mat_default_init();
        }

        return m;
    } else {
        fprintf(stderr, "ModelBin load type %d not implemented\n", type);
        return Mat_default_init();
    }

    return Mat_default_init();
}

ModelBinFromStdio ModelBinFromStdio_init(FILE *binfp) {
    ModelBinFromStdio modelBinFromStdio;
    modelBinFromStdio.modelbin.vec_load = ModelBinFromStdio_vec_load;
    modelBinFromStdio.binfp = binfp;
    return modelBinFromStdio;
}
#endif // NCNN_STDIO

static Mat ModelBinFromMemory_vec_load(ModelBin *mb, int w, int type) {
    ModelBinFromMemory *modelBinFromMemory = (ModelBinFromMemory *)mb;
    const unsigned char *mem = modelBinFromMemory->mem;
    if (!mem)
        return Mat_default_init();

    if (type == 0) {
        union {
            struct {
                unsigned char f0;
                unsigned char f1;
                unsigned char f2;
                unsigned char f3;
            };
            unsigned int tag;
        } flag_struct;

        memcpy(&flag_struct, mem, sizeof(flag_struct));
        mem += sizeof(flag_struct);

        unsigned int flag = flag_struct.f0 + flag_struct.f1 + flag_struct.f2 + flag_struct.f3;

        if (flag_struct.tag == 0x01306B47) {
            // half-precision data
            Mat m = Mat_from_float16((unsigned short *)mem, w);
            mem += alignSize(w * sizeof(unsigned short), 4);
            return m;
        } else if (flag_struct.tag == 0x000D4B38) {
            // int8 data
            Mat m = Mat_external_vec_init(w, (signed char *)mem, 1u, 0);
            mem += alignSize(w, 4);
            return m;
        } else if (flag_struct.tag == 0x0002C056) {
            // raw data with extra scaling
            Mat m = Mat_external_vec_init(w, (signed char *)mem, 4u, 0);
            mem += w * sizeof(float);
            return m;
        }

        if (flag != 0) {
            // quantized data
            const float *quantization_value = (const float *)mem;
            mem += 256 * sizeof(float);

            const unsigned char *index_array = (const unsigned char *)mem;
            mem += alignSize(w * sizeof(unsigned char), 4);

            Mat m = Mat_vec_init(w, (size_t)4u, 0);
            if (Mat_empty(&m)) {
                return m;
            }

            float *ptr = m.data;
            for (int i = 0; i < w; i++) {
                ptr[i] = quantization_value[index_array[i]];
            }

            return m;
        } else if (flag_struct.f0 == 0) {
            // raw data
            Mat m = Mat_external_vec_init(w, (signed char *)mem, 4u, 0);
            mem += w * sizeof(float);
            return m;
        }
    } else if (type == 1) {
        // raw data
        Mat m = Mat_external_vec_init(w, (signed char *)mem, 4u, 0);
        mem += w * sizeof(float);
        return m;
    } else {
        fprintf(stderr, "ModelBin load type %d not implemented\n", type);
        return Mat_default_init();
    }

    return Mat_default_init();
}

ModelBinFromMemory ModelBinFromMemory_init(const unsigned char *mem) {
    ModelBinFromMemory modelBinFromMemory;
    
    modelBinFromMemory.modelbin.vec_load = ModelBinFromMemory_vec_load;
    modelBinFromMemory.mem = mem;
    return modelBinFromMemory;
}

// ModelBinFromMatArray::ModelBinFromMatArray(const Mat *_weights)
//     : weights(_weights) {}

// Mat ModelBinFromMatArray::load(int /*w*/, int /*type*/) const {
//   if (!weights)
//     return Mat();

//   Mat m = weights[0];
//   weights++;
//   return m;
// }

static Mat ModelBinFromMatArray_vec_load(ModelBin *mb, int w, int type) {
    ModelBinFromMatArray *modelBinFromMatArray = (ModelBinFromMatArray *)mb;
    if (!modelBinFromMatArray->weights)
        return Mat_default_init();

    // Mat m = modelBinFromMatArray->weights[0];
    Mat m = Mat_default_init();
    Mat_assignment(&m, &(modelBinFromMatArray->weights[0]));
    modelBinFromMatArray->weights++;
    return m;
}

ModelBinFromMatArray ModelBinFromMatArray_init(const Mat *weights) {
    ModelBinFromMatArray modelBinFromMatArray;
    modelBinFromMatArray.modelbin.vec_load = ModelBinFromMatArray_vec_load;
    modelBinFromMatArray.weights = weights;
    return modelBinFromMatArray;
}
