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

#include "permute.h"
DEFINE_LAYER_CREATOR(Permute)



static int _Permute_load_param(Layer *ly, const ParamDict* pd)
{
    //order_type = pd.get(0, 0);
      Permute *pPermute = (Permute*)ly;
	pPermute->order_type = ParamDict_get_int(pd, 0, 0);

    return 0;
}

static int _Permute_forward_mat(Layer *ly,const Mat* bottom_blob, Mat* top_blob, const Option* opt)
{
    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    size_t elemsize = bottom_blob->elemsize;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int dims = bottom_blob->dims;
    Permute *pPermute = (Permute*)ly;
    if (dims == 2)
    {
        // order_type
        // 0 = w h
        // 1 = h w

        if (pPermute->order_type == 0)
        {
            //top_blob = bottom_blob;
             Mat_assignment(top_blob,bottom_blob);
        }
        else if (pPermute->order_type == 1)
        {
            //top_blob.create(h, w, elemsize, opt.blob_allocator);
            //if (top_blob.empty())
           Mat_image_create(top_blob, h, w, elemsize, opt->blob_allocator);
           if (Mat_empty(top_blob))
                return -100;

            //const float* ptr = bottom_blob;
            //float* outptr = top_blob;
			const float* ptr = (float*)bottom_blob->data;
			float* outptr = (float*)top_blob->data;

            for (int i = 0; i < w; i++)
            {
                for (int j = 0; j < h; j++)
                {
                    outptr[i*h + j] = ptr[j*w + i];
                }
            }
        }

        return 0;
    }

    // order_type
    // 0 = w h c
    // 1 = h w c
    // 2 = w c h
    // 3 = c w h
    // 4 = h c w
    // 5 = c h w

    if (pPermute->order_type == 0)
    {
		//top_blob = bottom_blob;
         Mat_assignment(top_blob,bottom_blob);
    }
    else if (pPermute->order_type == 1)
    {
        //top_blob.create(h, w, channels, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
       Mat_dim_create(top_blob, h, w, channels, elemsize, opt->blob_allocator);
       if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            //const float* ptr = bottom_blob.channel(q);
            //float* outptr = top_blob.channel(q);
			 const float* ptr = (float*)(Mat_channel(bottom_blob, q).data);
			 float* outptr = (float*)(Mat_channel(top_blob, q).data);
            for (int i = 0; i < w; i++)
            {
                for (int j = 0; j < h; j++)
                {
                    outptr[i*h + j] = ptr[j*w + i];
                }
            }
        }
    }
    else if (pPermute->order_type == 2)
    {
        //top_blob.create(w, channels, h, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
       Mat_dim_create(top_blob, w, channels, h, elemsize, opt->blob_allocator);
       if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<h; q++)
        {
            //float* outptr = top_blob.channel(q);
			float* outptr = (float*)(Mat_channel(top_blob, q).data);

            for (int i = 0; i < channels; i++)
            {
                //const float* ptr = bottom_blob.channel(i).row(q);
				Mat T0 = Mat_channel(bottom_blob,i);
				const float* ptr = Mat_row(&T0,q);
				

                for (int j = 0; j < w; j++)
                {
                    outptr[i*w + j] = ptr[j];
                }
            }
        }
    }
    else if (pPermute->order_type == 3)
    {
        //top_blob.create(channels, w, h, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
       Mat_dim_create(top_blob, channels, w, h, elemsize, opt->blob_allocator);
       if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<h; q++)
        {
            //float* outptr = top_blob.channel(q);
			float* outptr = (float*)(Mat_channel(top_blob, q).data);

            for (int i = 0; i < w; i++)
            {
                for (int j = 0; j < channels; j++)
                {
                    //const float* ptr = bottom_blob.channel(j).row(q);
				    Mat T0 = Mat_channel(bottom_blob,j);
				    const float* ptr = Mat_row(&T0,q);

                    outptr[i*channels + j] = ptr[i];
                }
            }
        }
    }
    else if (pPermute->order_type == 4)
    {
        //top_blob.create(h, channels, w, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
       Mat_dim_create(top_blob, h, channels, w, elemsize, opt->blob_allocator);
       if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<w; q++)
        {
            //float* outptr = top_blob.channel(q);
            float* outptr = (float*)(Mat_channel(top_blob, q).data);
            for (int i = 0; i < channels; i++)
            {
                //const float* ptr = bottom_blob.channel(i);
				const float* ptr = (float*)(Mat_channel(bottom_blob, i).data);

                for (int j = 0; j < h; j++)
                {
                    outptr[i*h + j] = ptr[j*w + q];
                }
            }
        }
    }
    else if (pPermute->order_type == 5)
    {
        //top_blob.create(channels, h, w, elemsize, opt.blob_allocator);
        //if (top_blob.empty())
       Mat_dim_create(top_blob, channels, h, w, elemsize, opt->blob_allocator);
       if (Mat_empty(top_blob))
            return -100;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<w; q++)
        {
            //float* outptr = top_blob.channel(q);
			float* outptr = (float*)(Mat_channel(top_blob, q).data);

            for (int i = 0; i < h; i++)
            {
                for (int j = 0; j < channels; j++)
                {
                    //const float* ptr = bottom_blob.channel(j);
					const float* ptr = (float*)(Mat_channel(bottom_blob, j).data);

                    outptr[i*channels + j] = ptr[i*w + q];
                }
            }
        }
    }

    return 0;
}

void Permute_init(Permute*pPermute)
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pPermute->layer));
    pPermute->layer.Layer_release = Permute_deinit;
    pPermute->layer.one_blob_only = true;
    pPermute->layer.support_inplace = false;
    pPermute->layer.load_param = _Permute_load_param;
    pPermute->layer.forward_mat = _Permute_forward_mat;
}
void Permute_deinit(Layer* ly){
    Layer_deinit(ly);
}
