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

#include "slice.h"

DEFINE_LAYER_CREATOR(Slice)

static int _Slice_load_param(Layer *ly, const ParamDict *pd) 
    {
        // slices = pd.get(0, Mat());
        // axis = pd.get(1, 0);
        fprintf(stdout, "%s,%s\n", __FILE__, __func__);
        Mat temp = Mat_default_init();;
        Slice *pSc = (Slice *)ly;
        temp = ParamDict_get_mat(pd, 0, &temp);
        Mat_assignment(&pSc->slices, &temp);
        pSc->axis = ParamDict_get_int(pd, 1, 0);
        Mat_release(&temp);
        return 0;
    }

    // int Slice::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
    static int _Slice_forward_vector(Layer * ly, const vector * /*Mat*/ bottom_blobs, vector * /*Mat*/ top_blobs,const Option *opt)
    {
        // const Mat& bottom_blob = bottom_blobs[0];
        // int dims = bottom_blob.dims;
        // size_t elemsize = bottom_blob.elemsize;
        // const int* slices_ptr = slices;
        Slice *pSc = (Slice *)ly;
        Mat *bottom_blob = (Mat *)vector_get_data(bottom_blobs, 0);
        int dims = bottom_blob->dims;
        size_t elemsize = bottom_blob->elemsize;
        const int *slices_ptr = (int *)pSc->slices.data;

        fprintf(stdout, "%s,%s\n", __FILE__, __func__);

        if (dims == 1) // axis == 0
        {
            // int w = bottom_blob.w;
            int w = bottom_blob->w;

            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (w - q) / (top_blobs.size() - i);
                    slice = (w - q) / (vector_get_num(top_blobs) - i);
                }

                // Mat& top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(slice, elemsize, opt.blob_allocator);
                Mat_vec_create(top_blob,slice, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

                const float *ptr = (const float *)bottom_blob->data + q;
                float *outptr = (float *)top_blob->data;
                memcpy(outptr, ptr, slice * elemsize);

                q += slice;
            }

            return 0;
        }

        if (dims == 2 && pSc->axis == 0) {
            // int w = bottom_blob.w;
            // int h = bottom_blob.h;
            int w = bottom_blob->w;
            int h = bottom_blob->h;

            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (h - q) / (top_blobs.size() - i);
                    slice = (h - q) / (vector_get_num(top_blobs) - i);
                }

                // Mat& top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(w, slice, elemsize, opt.blob_allocator);
                Mat_image_create(top_blob, w, slice, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

                int size = w * slice;

                // const float* ptr = bottom_blob.row(q);
                const float *ptr = Mat_row(bottom_blob, q);
                float *outptr = (float *)top_blob->data;
                memcpy(outptr, ptr, size * elemsize);

                q += slice;
            }

            return 0;
        }

        if (dims == 2 && pSc->axis == 1) {
            // int w = bottom_blob.w;
            // int h = bottom_blob.h;
            int w = bottom_blob->w;
            int h = bottom_blob->h;

            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (w - q) / (top_blobs.size() - i);
                    slice = (w - q) / (vector_get_num(top_blobs) - i);
                }

                // Mat& top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(slice, h, elemsize, opt.blob_allocator);
                Mat_image_create(top_blob, slice, h, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

#pragma omp parallel for num_threads(opt->num_threads)
                for (int j = 0; j < h; j++) {
                    // float* outptr = top_blob.row(j);
                    // const float* ptr = bottom_blob.row(j) + q;
                    float *outptr = Mat_row(top_blob, j);
                    const float *ptr = (float *)Mat_row(bottom_blob, j) + q;
                    memcpy(outptr, ptr, slice * elemsize);
                }

                q += slice;
            }

            return 0;
        }

        if (dims == 3 && pSc->axis == 0) {
            // int w = bottom_blob.w;
            // int h = bottom_blob.h;
            // int channels = bottom_blob.c;
            int w = bottom_blob->w;
            int h = bottom_blob->h;
            int channels = bottom_blob->c;

            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (channels - q) / (top_blobs.size() - i);
                    slice = (channels - q) / (vector_get_num(top_blobs) - i);
                }

                //Mat &top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(w, h, slice, elemsize, opt.blob_allocator);
                Mat_dim_create(top_blob, w, h, slice, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

                //int size = bottom_blob.cstep * slice;
                int size = bottom_blob->cstep * slice;

                // const float* ptr = bottom_blob.channel(q);
                const float *ptr = (float *)(Mat_channel(bottom_blob, q).data);
                float *outptr = (float *)top_blob->data;
                memcpy(outptr, ptr, size * elemsize);

                q += slice;
            }

            return 0;
        }

        if (dims == 3 && pSc->axis == 1) {
            // int w = bottom_blob.w;
            // int h = bottom_blob.h;
            // int channels = bottom_blob.c;
            int w = bottom_blob->w;
            int h = bottom_blob->h;
            int channels = bottom_blob->c;
            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (h - q) / (top_blobs.size() - i);
                    slice = (h - q) / (vector_get_num(top_blobs) - i);
                }

                // Mat& top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(w, slice, channels, elemsize, opt.blob_allocator);
                Mat_dim_create(top_blob, w, slice, channels, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

#pragma omp parallel for num_threads(opt->num_threads)
                for (int p = 0; p < channels; p++) {
                    int size = w * slice;

                    // float* outptr = top_blob.channel(p);
                    /// const float* ptr = bottom_blob.channel(p).row(q);
                    float *outptr = (float *)(Mat_channel(top_blob, p).data);
                    Mat T0 = Mat_channel(bottom_blob, p);
                    const float *ptr = Mat_row(&T0, q);
                    memcpy(outptr, ptr, size * elemsize);
                }

                q += slice;
            }

            return 0;
        }

        if (dims == 3 && pSc->axis == 2) {
            // int w = bottom_blob.w;
            // int h = bottom_blob.h;
            // int channels = bottom_blob.c;
            int w = bottom_blob->w;
            int h = bottom_blob->h;
            int channels = bottom_blob->c;
            int q = 0;
            // for (size_t i=0; i<top_blobs.size(); i++)
            for (size_t i = 0; i < vector_get_num(top_blobs); i++) {
                int slice = slices_ptr[i];
                if (slice == -233) {
                    // slice = (w - q) / (top_blobs.size() - i);
                    slice = (w - q) / (vector_get_num(top_blobs) - i);
                }

                // Mat& top_blob = top_blobs[i];
                Mat *top_blob = (Mat *)vector_get_data(top_blobs, i);
                // top_blob.create(slice, h, channels, elemsize, opt.blob_allocator);
                Mat_dim_create(top_blob, slice, h, channels, elemsize, opt->blob_allocator);
                // if (top_blob.empty())
                if (Mat_empty(top_blob))
                    return -100;

#pragma omp parallel for num_threads(opt->num_threads)
                for (int p = 0; p < channels; p++) {
                    // float* outptr = top_blob.channel(p);
                    // const Mat m = bottom_blob.channel(p);
                    float *outptr = (float *)(Mat_channel(top_blob, p).data);
                    const Mat m = Mat_channel(bottom_blob, p);

                    for (int j = 0; j < h; j++) {
                        // const float* ptr = m.row(j) + q;
                        const float *ptr = (float *)Mat_row(&m, j) + q;
                        memcpy(outptr, ptr, slice * elemsize);

                        outptr += slice;
                    }
                }

                q += slice;
            }

            return 0;
        }

        return 0;
    }

    void Slice_init(Slice * pSlice) {
        fprintf(stdout, "%s,%s\n", __FILE__, __func__);
        Layer_init(&(pSlice->layer));
        pSlice->layer.Layer_release = Slice_deinit;
        pSlice->slices = Mat_default_init();
        pSlice->layer.forward_vector = _Slice_forward_vector;
        pSlice->layer.load_param = _Slice_load_param;
    }
    void Slice_deinit(Layer * ly) {
        Slice *pSlice = (Slice *)ly;
        Layer_deinit(ly);
        Mat_deinit(&pSlice->slices);
    }
