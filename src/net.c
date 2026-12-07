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

#include "net.h"
#include "convolution.h"
#include "convolutiondepthwise.h"
#include "layer_type.h"
#include "modelbin.h"
#include "paramdict.h"
#include "relu.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if NCNN_BENCHMARK
#include "benchmark.h"
#endif // NCNN_BENCHMARK

void Net_init(Net *pnet) {
    //pnet->blobs = vector_create(sizeof(Blob), Blob_init, NULL);
    pnet->blobs = vector_create(sizeof(Blob), Blob_init, Blob_deinit);
    pnet->layers = vector_create(sizeof(Layer *), NULL, NULL);
    pnet->custom_layer_registry = vector_create(sizeof(layer_registry_entry), NULL, NULL);
    pnet->opt = Option_init();
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
}

void Net_deinit(Net *pnet) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    // vector_release(pnet->blobs);
    // vector_release(pnet->layers);
    // vector_release(pnet->custom_layer_registry);
    Net_clear(pnet);
}

#if NCNN_STRING
int Net_register_custom_layer_type(Net *net, const char *type, layer_creator_func creator) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int typeindex = layer_to_index(type);
    if (typeindex != -1) {
        fprintf(stderr, "can not register build-in layer type %s\n", type);
        return -1;
    }

    int custom_index = Net_custom_layer_to_index(net, type);
    if (custom_index == -1) {
        layer_registry_entry entry = {type, creator};
        // custom_layer_registry.push_back(entry);
        vector_push_data(net->custom_layer_registry, &entry);
    } else {
        fprintf(stderr, "overwrite existing custom layer type %s\n", type);
        // custom_layer_registry[custom_index].name = type;
        // custom_layer_registry[custom_index].creator = creator;
        layer_registry_entry *pclr = (layer_registry_entry *)vector_get_data(net->custom_layer_registry, custom_index);
        pclr->name = type;
        pclr->creator = creator;
    }

    return 0;
}
#endif // NCNN_STRING

int Net_register_custom_layer_index(Net *net, int index, layer_creator_func creator) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int custom_index = index & ~LayerType_CustomBit;
    if (index == custom_index) {
        fprintf(stderr, "can not register build-in layer index %d\n", custom_index);
        return -1;
    }

    if ((int)vector_get_num(net->custom_layer_registry) <= custom_index) {
#if NCNN_STRING
        layer_registry_entry dummy = {"", 0};
#else
        layer_registry_entry dummy = {0};
#endif // NCNN_STRING
       // custom_layer_registry.resize(custom_index + 1, dummy);
        vector_resize(net->custom_layer_registry, (custom_index + 1));
        vector_set_data(net->custom_layer_registry, custom_index + 1, &dummy);
    }
    layer_registry_entry *temp_custom_layer_entry =
        (layer_registry_entry *)vector_get_data(net->custom_layer_registry, custom_index);
    if (temp_custom_layer_entry->creator) {
        fprintf(stderr, "overwrite existing custom layer index %d\n", custom_index);
    }

    temp_custom_layer_entry->creator = creator;
    return 0;
}

#if NCNN_STDIO
#if NCNN_STRING
int Net_load_param_file(Net *net, FILE *fp) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int magic = 0;
    int nbr = fscanf(fp, "%d", &magic);
    if (nbr != 1) {
        fprintf(stderr, "issue with param file\n");
        return -1;
    }
    if (magic != 7767517) {
        fprintf(stderr, "param is too old, please regenerate\n");
        return -1;
    }

    // parse
    int layer_count = 0;
    int blob_count = 0;
    nbr = fscanf(fp, "%d %d", &layer_count, &blob_count);
    if (nbr != 2 || layer_count <= 0 || blob_count <= 0) {
        fprintf(stderr, "issue with param file\n");
        return -1;
    }

    // layers.resize((size_t)layer_count);
    // blobs.resize((size_t)blob_count);
    vector_resize(net->layers, layer_count);
    vector_resize(net->blobs, blob_count);
    ParamDict pd;
    ParamDict_init(&pd);
    int blob_index = 0;
    for (int i = 0; i < layer_count; i++) {
        int nscan = 0;

        char layer_type[257];
        char layer_name[257];
        int bottom_count = 0;
        int top_count = 0;
        nscan = fscanf(fp, "%256s %256s %d %d", layer_type, layer_name, &bottom_count, &top_count);
        if (nscan != 4) {
            continue;
        }

        Layer *layer = create_layer_type(layer_type);
        if (!layer) {
            //            layer = create_custom_layer(layer_type);
            layer = Net_create_custom_layer_type(net, layer_type);
        }
        if (!layer) {
            fprintf(stderr, "line:%d,layer %s not exists or registered\n", __LINE__, layer_type);
            Net_clear(net);
            return -1;
        }

        // layer->type = std::string(layer_type);
        // layer->name = std::string(layer_name);
        strcpy(layer->type, layer_type);
        strcpy(layer->name, layer_name);

        // layer->bottoms.resize(bottom_count);
        vector_resize(layer->bottoms, bottom_count);
        for (int j = 0; j < bottom_count; j++) {
            char bottom_name[257];
            nscan = fscanf(fp, "%256s", bottom_name);
            if (nscan != 1) {
                continue;
            }

            int bottom_blob_index = Net_find_blob_index_by_name(net, bottom_name);
            if (bottom_blob_index == -1) {
                // Blob &blob = blobs[blob_index];
                Blob *pblob = (Blob *)vector_get_data(net->blobs, blob_index);
                bottom_blob_index = blob_index;
                // blob.name = std::string(bottom_name);
                strcpy(pblob->name, bottom_name);
                blob_index++;
            }

            // Blob &blob = blobs[bottom_blob_index];
            Blob *pblob = (Blob *)vector_get_data(net->blobs, bottom_blob_index);
            // blob.consumers.push_back(i);
            vector_push_data(pblob->consumers, &i);

            // layer->bottoms[j] = bottom_blob_index;
            vector_set_data(layer->bottoms, j, &bottom_blob_index);
        }

        // layer->tops.resize(top_count);
        vector_resize(layer->tops, top_count);
        for (int j = 0; j < top_count; j++) {
            // Blob &blob = blobs[blob_index];
            Blob *blob = vector_get_data(net->blobs, blob_index);
            char blob_name[257];
            nscan = fscanf(fp, "%256s", blob_name);
            if (nscan != 1) {
                continue;
            }

            // blob.name = std::string(blob_name);
            strcpy(blob->name, blob_name);
            //             fprintf(stderr, "new blob %s\n", blob_name);

            blob->producer = i;

            // layer->tops[j] = blob_index;
            vector_set_data(layer->tops, j, &blob_index);
            blob_index++;
        }

        // layer specific params
        // int pdlr = pd.load_param(fp);
        int pdlr = ParamDict_load_param_from_file(&pd, fp);
        if (pdlr != 0) {
            fprintf(stderr, "ParamDict load_param failed\n");
            continue;
        }

        // int lr = layer->load_param(pd);
        int lr = layer->load_param(layer, &pd);
        if (lr != 0) {
            fprintf(stderr, "layer load_param failed\n");
            continue;
        }

        // layers[i] = layer;
        vector_set_data(net->layers, i, &layer);
    }

    return 0;
}

#if _MSC_VER
static inline int mem_sscanf_with_n(Net *net, int *_internal_nconsumed_ptr, const char **ptr, const char *format, ...) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    *_internal_nconsumed_ptr = 0;

    va_list args;
    va_start(args, format);

    int _n = vsscanf(*ptr, format, args);

    va_end(args);

    *ptr += *_internal_nconsumed_ptr;

    return *_internal_nconsumed_ptr > 0 ? _n : 0;
}
#define mem_sscanf(ptr, format, ...)                                                                                   \
    mem_sscanf_with_n(&_internal_nconsumed, &ptr, format "%n", __VA_ARGS__, &_internal_nconsumed)
#else
// return value from macro requires gcc extension https://gcc.gnu.org/onlinedocs/gcc/Statement-Exprs.html
#define mem_sscanf(ptr, format, ...)                                                                                   \
    ({                                                                                                                 \
        int _b = 0;                                                                                                    \
        int _n = sscanf(ptr, format "%n", __VA_ARGS__, &_b);                                                           \
        ptr += _b;                                                                                                     \
        _b > 0 ? _n : 0;                                                                                               \
    })
#endif // _MSC_VER

int Net_load_param_mem(Net *net, const char *_mem) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

#if _MSC_VER
    int _internal_nconsumed;
#endif

    int magic = 0;
    const char *mem = _mem;
    mem_sscanf(mem, "%d", &magic);
    if (magic != 7767517) {
        fprintf(stderr, "param is too old, please regenerate\n");
        return -1;
    }

    // parse
    int layer_count = 0;
    int blob_count = 0;
    mem_sscanf(mem, "%d %d", &layer_count, &blob_count);

    // layers.resize((size_t)layer_count);
    // blobs.resize((size_t)blob_count);
    vector_resize(net->layers, layer_count);
    vector_resize(net->blobs, blob_count);

    ParamDict pd;
    ParamDict_init(&pd);

    int blob_index = 0;
    for (int i = 0; i < layer_count; i++) {
        int nscan = 0;

        char layer_type[257];
        char layer_name[257];
        int bottom_count = 0;
        int top_count = 0;
        nscan = mem_sscanf(mem, "%256s %256s %d %d", layer_type, layer_name, &bottom_count, &top_count);
        if (nscan != 4) {
            continue;
        }

        Layer *layer = create_layer_type(layer_type);
        if (!layer) {
            layer = Net_create_custom_layer_type(net, layer_type);
        }
        if (!layer) {
            fprintf(stderr, "line:%d,layer %s not exists or registered\n", __LINE__, layer_type);
            Net_clear(net);
            return -1;
        }

        // layer->type = std::string(layer_type);
        // layer->name = std::string(layer_name);
        strcpy(layer->type, layer_type);
        strcpy(layer->name, layer_name);

        // layer->bottoms.resize(bottom_count);
        vector_resize(layer->bottoms, bottom_count);
        for (int j = 0; j < bottom_count; j++) {
            char bottom_name[257];
            nscan = mem_sscanf(mem, "%256s", bottom_name);
            if (nscan != 1) {
                continue;
            }

            int bottom_blob_index = Net_find_blob_index_by_name(net, bottom_name);
            if (bottom_blob_index == -1) {
                // Blob &blob = blobs[blob_index];
                Blob *pblob = (Blob *)vector_get_data(net->blobs, blob_index);
                bottom_blob_index = blob_index;

                // blob.name = std::string(bottom_name);
                strcpy(pblob->name, bottom_name);
                //                 fprintf(stderr, "new blob %s\n", bottom_name);

                blob_index++;
            }

            // Blob &blob = blobs[bottom_blob_index];
            Blob *pblob = (Blob *)vector_get_data(net->blobs, bottom_blob_index);
            // blob.consumers.push_back(i);
            vector_push_data(pblob->consumers, &i);

            // layer->bottoms[j] = bottom_blob_index;
            vector_set_data(layer->bottoms, j, &bottom_blob_index);
        }

        // layer->tops.resize(top_count);
        vector_resize(layer->tops, top_count);
        for (int j = 0; j < top_count; j++) {
            // Blob &blob = blobs[blob_index];
            Blob *blob = vector_get_data(net->blobs, blob_index);
            char blob_name[257];
            nscan = mem_sscanf(mem, "%256s", blob_name);
            if (nscan != 1) {
                continue;
            }

            // blob.name = std::string(blob_name);
            strcpy(blob->name, blob_name);
            //             fprintf(stderr, "new blob %s\n", blob_name);

            blob->producer = i;

            // layer->tops[j] = blob_index;
            vector_set_data(layer->tops, j, &blob_index);
            blob_index++;
        }

        // layer specific params
        // int pdlr = pd.load_param_mem(mem);
        int pdlr = ParamDict_load_param_mem(&pd, mem);
        if (pdlr != 0) {
            fprintf(stderr, "ParamDict load_param failed\n");
            continue;
        }

        // int lr = layer->load_param(pd);
        int lr = layer->load_param(layer, &pd);
        if (lr != 0) {
            fprintf(stderr, "layer load_param failed\n");
            continue;
        }

        // layers[i] = layer;
        vector_set_data(net->layers, i, &layer);
    }

    return 0;
}

int Net_load_param_protopath(Net *net, const char *protopath) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    FILE *fp = fopen(protopath, "rb");
    if (!fp) {
        fprintf(stderr, "fopen %s failed\n", protopath);
        return -1;
    }

    int ret = Net_load_param_file(net, fp);
    Layer *layer = *(Layer **)vector_get_data(net->layers, 0);
    fclose(fp);

    return ret;
}
#endif // NCNN_STRING

bool readValue(int val, FILE *fp) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    size_t res = fread(&val, sizeof(int), 1, fp);
    if (res != 1) {
        fprintf(stderr, "issue with param file reading\n");
        return false;
    }
    return true;
}

int Net_load_param_bin(Net *net, FILE *fp) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int magic = 0;
    if (!readValue(magic, fp))
        return -1;
    if (magic != 7767517) {
        fprintf(stderr, "param is too old, please regenerate\n");
        return -1;
    }

    int layer_count = 0;
    if (!readValue(layer_count, fp))
        return -1;

    int blob_count = 0;
    if (!readValue(blob_count, fp))
        return -1;

    // layers.resize(layer_count);
    // blobs.resize(blob_count);
    vector_resize(net->layers, layer_count);
    vector_resize(net->blobs, blob_count);

    ParamDict pd;
    ParamDict_init(&pd);

    for (int i = 0; i < layer_count; i++) {
        int typeindex = 0;
        if (!readValue(typeindex, fp))
            return -1;

        int bottom_count = 0;
        if (!readValue(bottom_count, fp))
            return -1;

        int top_count = 0;
        if (!readValue(top_count, fp))
            return -1;

        Layer *layer = create_layer(typeindex);
        if (!layer) {
            int custom_index = typeindex & ~LayerType_CustomBit;
            layer = Net_create_custom_layer_index(net, custom_index);
        }
        if (!layer) {
            fprintf(stderr, "layer %d not exists or registered\n", typeindex);
            Net_clear(net);
            return -1;
        }

        //         layer->type = std::string(layer_type);
        //         layer->name = std::string(layer_name);
        //         fprintf(stderr, "new layer %d\n", typeindex);

        // layer->bottoms.resize(bottom_count);
        vector_resize(layer->bottoms, bottom_count);
        for (int j = 0; j < bottom_count; j++) {
            int bottom_blob_index = 0;
            if (!readValue(bottom_blob_index, fp))
                return -1;

            // Blob &blob = blobs[bottom_blob_index];
            Blob *pblob = (Blob *)vector_get_data(net->blobs, bottom_blob_index);
            // blob.consumers.push_back(i);
            vector_push_data(pblob->consumers, &i);

            // layer->bottoms[j] = bottom_blob_index;
            vector_set_data(layer->bottoms, j, &bottom_blob_index);
        }

        // layer->tops.resize(top_count);
        vector_resize(layer->tops, top_count);
        for (int j = 0; j < top_count; j++) {
            int top_blob_index = 0;
            if (!readValue(top_blob_index, fp))
                return -1;

            // Blob &blob = blobs[top_blob_index];
            Blob *blob = vector_get_data(net->blobs, top_blob_index);

            //             blob.name = std::string(blob_name);
            //             fprintf(stderr, "new blob %s\n", blob_name);

            blob->producer = i;

            // layer->tops[j] = top_blob_index;
            vector_set_data(layer->tops, j, &top_blob_index);
        }

        // layer specific params
        // int pdlr = pd.load_param_bin(fp);
        int pdlr = ParamDict_load_param_from_file(&pd, fp);
        if (pdlr != 0) {
            fprintf(stderr, "ParamDict load_param failed\n");
            continue;
        }

        // int lr = layer->load_param(pd);
        int lr = layer->load_param(layer, &pd);
        if (lr != 0) {
            fprintf(stderr, "layer load_param failed\n");
            continue;
        }

        // layers[i] = layer;
        vector_set_data(net->layers, i, &layer);
    }

    return 0;
}

int Net_load_param_bin_protopath(Net *net, const char *protopath) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    FILE *fp = fopen(protopath, "rb");
    if (!fp) {
        fprintf(stderr, "fopen %s failed\n", protopath);
        return -1;
    }

    int ret = Net_load_param_bin(net, fp);

    fclose(fp);

    return ret;
}

int Net_load_model_file(Net *net, FILE *fp) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    //    if (layers.empty()) {
    if (0==vector_get_num(net->layers)) {
        fprintf(stderr, "network graph not ready\n");
        return -1;
    }

    // load file
    int ret = 0;

    // ModelBinFromStdio mb(fp);

    ModelBinFromStdio mb = ModelBinFromStdio_init(fp);
    ModelBin *pmb = (ModelBin *)&mb;
    // for (size_t i=0; i<layers.size(); i++)
    for (size_t i = 0; i<vector_get_num(net->layers); i++) {
        // Layer* layer = layers[i];
        Layer *layer = *(Layer **)vector_get_data(net->layers, i);

        // Here we found inconsistent content in the parameter file.
        if (!layer) {
            fprintf(stderr, "load_model error at layer %d, parameter file has inconsistent content.\n", (int)i);
            ret = -1;
            break;
        }

        int lret = layer->load_model(layer, (const ModelBin*)&mb);
        if (lret != 0) {
            fprintf(stderr, "layer load_model %d failed\n", (int)i);
            ret = -1;
            break;
        }

        int cret = layer->create_pipeline(layer, &(net->opt));
        if (cret != 0) {
            fprintf(stderr, "layer create_pipeline %d failed\n", (int)i);
            ret = -1;
            break;
        }
    }
    Net_fuse_network(net);

    return ret;
}

int Net_load_model_modelpath(Net *net, const char *modelpath) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    FILE *fp = fopen(modelpath, "rb");
    if (!fp) {
        fprintf(stderr, "fopen %s failed\n", modelpath);
        return -1;
    }

    int ret = Net_load_model_file(net, fp);

    fclose(fp);

    return ret;
}
#endif // NCNN_STDIO

int Net_load_param(Net *net, const unsigned char *_mem) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    if ((uintptr_t)_mem & 0x3) {
        // reject unaligned memory
        fprintf(stderr, "memory not 32-bit aligned at %p\n", _mem);
        return -1;
    }

    const unsigned char *mem = _mem;

    int magic = *(int *)(mem);
    mem += 4;

    if (magic != 7767517) {
        fprintf(stderr, "param is too old, please regenerate\n");
        return -1;
    }

    int layer_count = *(int *)(mem);
    mem += 4;

    int blob_count = *(int *)(mem);
    mem += 4;

    // net->layers.resize(layer_count);
    // net->blobs.resize(blob_count);
    vector_resize(net->layers, layer_count);
    vector_resize(net->blobs, blob_count);
    ParamDict pd;
    ParamDict_init(&pd);

    for (int i = 0; i < layer_count; i++) {
        int typeindex = *(int *)mem;
        mem += 4;

        int bottom_count = *(int *)mem;
        mem += 4;

        int top_count = *(int *)mem;
        mem += 4;

        Layer *layer = create_layer(typeindex);
        if (!layer) {
            int custom_index = typeindex & ~LayerType_CustomBit;
            layer = Net_create_custom_layer_index(net, custom_index);
        }
        if (!layer) {
            fprintf(stderr, "layer %d not exists or registered\n", typeindex);
            Net_clear(net);
            return -1;
        }

        //         layer->type = std::string(layer_type);
        //         layer->name = std::string(layer_name);
        //         fprintf(stderr, "new layer %d\n", typeindex);

        // layer->bottoms.resize(bottom_count);
        vector_resize(layer->bottoms, bottom_count);
        for (int j = 0; j < bottom_count; j++) {
            int bottom_blob_index = *(int *)mem;
            mem += 4;

            // Blob& blob = blobs[bottom_blob_index];
            Blob *blob = vector_get_data(net->blobs, bottom_blob_index);

            // blob.consumers.push_back(i);
            vector_push_data(blob->consumers, &i);
            // layer->bottoms[j] = bottom_blob_index;
            vector_set_data(layer->bottoms, j, &bottom_blob_index);
        }

        // layer->tops.resize(top_count);
        vector_resize(layer->tops, top_count);
        for (int j = 0; j < top_count; j++) {
            int top_blob_index = *(int *)mem;
            mem += 4;

            // Blob& blob = blobs[top_blob_index];
            Blob *blob = vector_get_data(net->blobs, top_blob_index);

            //             blob.name = std::string(blob_name);
            //             fprintf(stderr, "new blob %s\n", blob_name);

            blob->producer = i;

            // layer->tops[j] = top_blob_index;
            vector_set_data(layer->tops, j, &top_blob_index);
        }

        // layer specific params
        int pdlr = ParamDict_load_param(&pd, mem);
        if (pdlr != 0) {
            fprintf(stderr, "ParamDict load_param failed\n");
            continue;
        }

        int lr = layer->load_param(layer, &pd);
        if (lr != 0) {
            fprintf(stderr, "layer load_param failed\n");
            continue;
        }

        // layers[i] = layer;
        vector_set_data(net->layers, i, &layer);
    }

    return mem - _mem;
}

int Net_load_model(Net *net, const unsigned char *_mem) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // if (layers.empty())
    if (vector_get_num(net->layers) == 0) {
        fprintf(stderr, "network graph not ready\n");
        return -1;
    }

    if ((uintptr_t)_mem & 0x3) {
        // reject unaligned memory
        fprintf(stderr, "memory not 32-bit aligned at %p\n", _mem);
        return -1;
    }

    const unsigned char *mem = _mem;
    // ModelBinFromMemory mb(mem);
    ModelBinFromMemory mb = ModelBinFromMemory_init(mem);
    ModelBin *pmb = (ModelBin *)&mb;
    // for (size_t i=0; i<layers.size(); i++)
    for (size_t i = 0; vector_get_num(net->layers); i++) {
        // Layer* layer = layers[i];
        Layer *layer = *(Layer **)vector_get_data(net->layers, i);
        // Here we found inconsistent content in the parameter file.
        if (!layer) {
            fprintf(stderr, "load_model error at layer %d, parameter file has inconsistent content.\n", (int)i);
            return -1;
        }

        int lret = layer->load_model(layer, pmb);
        if (lret != 0) {
            fprintf(stderr, "layer load_model failed\n");
            return -1;
        }

        int cret = layer->create_pipeline(layer, &(net->opt));
        if (cret != 0) {
            fprintf(stderr, "layer create_pipeline failed\n");
            return -1;
        }
    }

    return mem - _mem;
}

int Net_fuse_network(Net *net) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // set the int8 op fusion:requantize
#if NCNN_STRING && NCNN_REQUANT
    // fprintf(stderr, "Test op fusion to int8 implement:\n");
    // parse the network whether is a quantization model
    bool net_quantized = false;
    for (size_t i = 0; i < layers.size(); i++) {
        Layer *layer = layers[i];
        if (layer->type == "Convolution" || layer->type == "ConvolutionDepthWise") {
            if (layer->type == "Convolution" && (((Convolution *)layer)->use_int8_inference == false))
                continue;
            if (layer->type == "ConvolutionDepthWise" && (((ConvolutionDepthWise *)layer)->use_int8_inference == false))
                continue;
            net_quantized = true;
        }
    }

    if (net_quantized == false)
        return 0;

    for (size_t i = 0; i < layers.size(); i++) {
        Layer *layer = layers[i];

        if (layer->type == "Convolution" || layer->type == "ConvolutionDepthWise") {
            if (layer->type == "Convolution" && (((Convolution *)layer)->use_int8_inference == false))
                continue;
            if (layer->type == "ConvolutionDepthWise" && (((ConvolutionDepthWise *)layer)->use_int8_inference == false))
                continue;

            for (size_t n = 0; n < blobs[layer->tops[0]].consumers.size(); n++) {
                int layer_next_index = blobs[layer->tops[0]].consumers[n];
                Layer *layer_next = layers[layer_next_index];

                if (layer_next->type == "Convolution" || layer_next->type == "ConvolutionDepthWise") {
                    if (layer_next->type == "Convolution" && ((Convolution *)layer_next)->use_int8_inference == false)
                        continue;
                    if (layer_next->type == "ConvolutionDepthWise" &&
                        ((ConvolutionDepthWise *)layer_next)->use_int8_inference == false)
                        continue;

                    // fprintf(stderr, "%s, %s\n", layer->name.c_str(), layer_next->name.c_str());
                    if (layer->type == "Convolution" && layer_next->type == "Convolution") {
                        ((Convolution *)layer)->use_int8_requantize = true;
                        ((Convolution *)layer)->top_blob_int8_scale =
                            ((Convolution *)layer_next)->bottom_blob_int8_scale;
                        ((Convolution *)layer)->create_requantize_op();
                    } else if (layer->type == "ConvolutionDepthWise" && layer_next->type == "Convolution") {
                        ((ConvolutionDepthWise *)layer)->use_int8_requantize = true;
                        ((ConvolutionDepthWise *)layer)->top_blob_int8_scale =
                            ((Convolution *)layer_next)->bottom_blob_int8_scale;
                        ((ConvolutionDepthWise *)layer)->create_requantize_op();
                    } else if (layer->type == "Convolution" && layer_next->type == "ConvolutionDepthWise") {
                        ((Convolution *)layer)->use_int8_requantize = true;
                        ((Convolution *)layer)->top_blob_int8_scale =
                            ((ConvolutionDepthWise *)layer_next)->bottom_blob_int8_scales[0];
                        ((Convolution *)layer)->create_requantize_op();
                    } else {
                        ((ConvolutionDepthWise *)layer)->use_int8_requantize = true;
                        ((ConvolutionDepthWise *)layer)->top_blob_int8_scale =
                            ((ConvolutionDepthWise *)layer_next)->bottom_blob_int8_scales[0];
                        ((ConvolutionDepthWise *)layer)->create_requantize_op();
                    }
                } else if (layer_next->type == "ReLU") {
                    int layer_next_2_index = blobs[layer_next->tops[0]].consumers[0];
                    Layer *layer_next_2 = layers[layer_next_2_index];

                    if (layer_next_2->type == "Convolution" || layer_next_2->type == "ConvolutionDepthWise") {
                        if (layer_next_2->type == "Convolution" &&
                            ((Convolution *)layer_next_2)->use_int8_inference == false)
                            continue;
                        if (layer_next_2->type == "ConvolutionDepthWise" &&
                            ((ConvolutionDepthWise *)layer_next_2)->use_int8_inference == false)
                            continue;

                        fprintf(stderr, "%s, %s, %s\n", layer->name.c_str(), layer_next->name.c_str(),
                                layer_next_2->name.c_str());
                        if (layer->type == "Convolution" && layer_next_2->type == "Convolution") {
                            ((Convolution *)layer)->use_int8_requantize = true;
                            ((Convolution *)layer)->top_blob_int8_scale =
                                ((Convolution *)layer_next_2)->bottom_blob_int8_scale;
                            ((Convolution *)layer)->create_requantize_op();
                        } else if (layer->type == "ConvolutionDepthWise" && layer_next_2->type == "Convolution") {
                            ((ConvolutionDepthWise *)layer)->use_int8_requantize = true;
                            ((ConvolutionDepthWise *)layer)->top_blob_int8_scale =
                                ((Convolution *)layer_next_2)->bottom_blob_int8_scale;
                            ((ConvolutionDepthWise *)layer)->create_requantize_op();
                        } else if (layer->type == "Convolution" && layer_next_2->type == "ConvolutionDepthWise") {
                            ((Convolution *)layer)->use_int8_requantize = true;
                            ((Convolution *)layer)->top_blob_int8_scale =
                                ((ConvolutionDepthWise *)layer_next_2)->bottom_blob_int8_scales[0];
                            ((Convolution *)layer)->create_requantize_op();
                        } else {
                            ((ConvolutionDepthWise *)layer)->use_int8_requantize = true;
                            ((ConvolutionDepthWise *)layer)->top_blob_int8_scale =
                                ((ConvolutionDepthWise *)layer_next_2)->bottom_blob_int8_scales[0];
                            ((ConvolutionDepthWise *)layer)->create_requantize_op();
                        }
                    } else if (layer_next_2->type == "Split") {
                        bool all_conv = true;
                        for (size_t i = 0; i < layer_next_2->tops.size(); i++) {
                            int layer_next_3_index = blobs[layer_next_2->tops[i]].consumers[0];
                            if (layers[layer_next_3_index]->type != "Convolution" &&
                                layers[layer_next_3_index]->type != "ConvolutionDepthWise" &&
                                layers[layer_next_3_index]->type != "PriorBox") {
                                // fprintf(stderr, "%s, %s, %s, %s\n", layer->name.c_str(), layer_next->name.c_str(),
                                // layer_next_2->name.c_str(), layers[layer_next_3_index]->name.c_str());
                                all_conv = false;
                            }
                        }

                        if (all_conv == true && layer_next_2->tops.size() >= size_t(2)) {
                            // fprintf(stderr, "%s, %s, %s, ", layer->name.c_str(), layer_next->name.c_str(),
                            // layer_next_2->name.c_str());
                            for (size_t i = 0; i < layer_next_2->tops.size(); i++) {
                                int layer_next_3_index = blobs[layer_next_2->tops[i]].consumers[0];
                                Layer *layer_next_3 = layers[layer_next_3_index];

                                // fprintf(stderr, "%s, ", layer_next_3->name.c_str());
                                if (layer_next_3->type == "Convolution") {
                                    ((Convolution *)layer)->top_blob_int8_scale =
                                        ((Convolution *)layer_next_3)->bottom_blob_int8_scale;
                                }
                            }

                            ((Convolution *)layer)->use_int8_requantize = true;
                            ((Convolution *)layer)->create_requantize_op();
                            // fprintf(stderr, "\n");
                        }
                    } else {
                        // fprintf(stderr, "%s, %s\n", layer->name.c_str(), layer_next->name.c_str());
                    }
                } else if (layer_next->type == "Pooling") {
                    // ToDo
                } else {
                    // fprintf(stderr, "%s\n", layer->name.c_str());
                }
            }
        }
    }
#endif
    return 0;
}

void Net_clear(Net *net) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // blobs.clear();
    vector_release(net->blobs);
    // for (size_t i=0; i<layers.size(); i++)
    for (size_t i = 0; i < vector_get_num(net->layers); i++) {
        // int dret = layers[i]->destroy_pipeline(opt);
        Layer *ly = *((Layer **)vector_get_data(net->layers, i)); //这里是指针的指针
        int dret = ly->destroy_pipeline(ly, &(net->opt));
        if (dret != 0) {
            fprintf(stderr, "layer destroy_pipeline failed\n");
            // ignore anyway
        }

        // delete layers[i];
        if(NULL!=ly)
        {
            ly->Layer_release(ly);
            free(ly);
        }
    }
    // layers.clear();
    vector_release(net->layers);
    vector_release(net->custom_layer_registry);
}

Extractor Net_create_extractor(Net *net) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Extractor ex;
    Extractor_init(&ex, net, vector_get_num(net->blobs));
    // return Extractor(this, blobs.size());
    return ex;
}

#if NCNN_STRING
int Net_find_blob_index_by_name(const Net *net, const char *name) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    int blobs_size = vector_get_num(net->blobs);
    for (size_t i = 0; i < blobs_size; i++) {
        const Blob *blob = vector_get_data(net->blobs, i);
        if (!strcmp(blob->name, name)) {
            return i;
        }
    }

    fprintf(stderr, "find_blob_index_by_name %s failed\n", name);
    return -1;
}

int Net_find_layer_index_by_name(const Net *net, const char *name) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // for (size_t i = 0; i < layers.size(); i++) {
    //     const Layer *layer = layers[i];
    //     if (layer->name == name) {
    //         return i;
    //     }
    // }
    int layers_size = vector_get_num(net->layers);
    for (size_t i = 0; i < layers_size; i++) {
        const Layer *ly = *(Layer **)vector_get_data(net->layers, i);
        if (!strcmp(ly->name, name)) {
            return i;
        }
    }
    fprintf(stderr, "find_layer_index_by_name %s failed\n", name);
    return -1;
}

int Net_custom_layer_to_index(Net *net, const char *type) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // const int custom_layer_registry_entry_count = custom_layer_registry.size();
    // for (int i = 0; i < custom_layer_registry_entry_count; i++) {
    //     if (strcmp(type, custom_layer_registry[i].name) == 0)
    //         return i;
    // }
    int custom_layer_registry_entry_count = vector_get_num(net->custom_layer_registry);
    for (size_t i = 0; i < custom_layer_registry_entry_count; i++) {
        const layer_registry_entry *cr = vector_get_data(net->custom_layer_registry, i);
        if (!strcmp(type, cr->name)) {
            return i;
        }
    }
    return -1;
}

Layer *Net_create_custom_layer_type(Net *net, const char *type) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int index = Net_custom_layer_to_index(net, type);
    if (index == -1)
        return 0;

    return Net_create_custom_layer_index(net, index);
}
#endif // NCNN_STRING

Layer *Net_create_custom_layer_index(Net *net, int index) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // const int custom_layer_registry_entry_count = custom_layer_registry.size();
    const int custom_layer_registry_entry_count = vector_get_num(net->custom_layer_registry);

    if (index < 0 || index >= custom_layer_registry_entry_count)
        return 0;

    // layer_creator_func layer_creator = custom_layer_registry[index].creator;
    layer_registry_entry *lyey = vector_get_data(net->custom_layer_registry, index);
    layer_creator_func layer_creator = lyey->creator;
    if (!layer_creator)
        return 0;

    return layer_creator();
}
#if 1 // for record result
int recursion_cnt = 0;
FILE *fp = NULL;
#include <fcntl.h>
#include <stdio.h>
#endif
int Net_forward_layer(const Net *net, int layer_index, vector *blob_mats, Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
#if 1 // for record result
    recursion_cnt++;
    if (fp == NULL) {
        fp = fopen("record_c", "w");
    }
    int mat_num = vector_get_num(blob_mats);
    fprintf(fp, "%03d", recursion_cnt);
    for (int i = 0; i < mat_num; ++i) {
        if (i % 16 == 0) {
            fprintf(fp, "\n    ");
        }
        Mat *pMat = vector_get_data(blob_mats, i);
        if (pMat->data == NULL) {
            fprintf(fp, "       null");
        } else {
            float f = *((float*)pMat->data);
            if ( f > 0) {
                fprintf(fp, "  %.7f", *((float*)pMat->data));
            } else {
                fprintf(fp, " %.7f", *((float*)pMat->data));
            }
        }
    }
    fprintf(fp, "\n");
#endif
    // const Layer* layer = layers[layer_index];
    const Layer *layer = *(Layer **)vector_get_data(net->layers, layer_index);
    // fprintf(stderr, "forward_layer %d %s\n", layer_index, layer->name.c_str());

    if (layer->one_blob_only) {
        // load bottom blob
        // int bottom_blob_index = layer->bottoms[0];
        int bottom_blob_index = *(int *)vector_get_data(layer->bottoms, 0);
        // int top_blob_index = layer->tops[0];
        int top_blob_index = *(int *)vector_get_data(layer->tops, 0);

        // if (blob_mats[bottom_blob_index].dims == 0)
        Mat *bmat = vector_get_data(blob_mats, bottom_blob_index);
        if (bmat->dims == 0) {
            // int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, opt);
            Blob *bb = vector_get_data(net->blobs, bottom_blob_index);
            int ret = Net_forward_layer(net, bb->producer, blob_mats, opt);
            if (ret != 0)
                return ret;
        }

        // Mat bottom_blob = blob_mats[bottom_blob_index];
        Mat bottom_blob = Mat_default_init();
        Mat *p_bottom_blob = vector_get_data(blob_mats, bottom_blob_index);
        Mat_assignment(&bottom_blob, p_bottom_blob);
        if (opt->lightmode) {
            // delete after taken in light mode
            // blob_mats[bottom_blob_index].release();
            Mat_release(p_bottom_blob);
            // deep copy for inplace forward if data is shared
            // if (layer->support_inplace && *bottom_blob.refcount != 1)
            if (layer->support_inplace && *(bottom_blob.refcount) != 1) {
                // bottom_blob = bottom_blob.clone();
                Mat tmp = Mat_clone(&bottom_blob, 0);
                Mat_assignment(&bottom_blob, &tmp);
                Mat_release(&tmp);
            }
        }

        // if (opt->use_packing_layout) {
        //     int elempack = layer->support_packing ? 4 : 1;

        //     Mat bottom_blob_packed = Mat_default_init();
        //     convert_packing(&bottom_blob, &bottom_blob_packed, elempack, opt);
        //     // bottom_blob = bottom_blob_packed;
        //     Mat_assignment(&bottom_blob, &bottom_blob_packed);
        // }

        // forward
        if (opt->lightmode && layer->support_inplace) {
            // Mat& bottom_top_blob = bottom_blob;
            Mat *bottom_top_blob = &bottom_blob;
#if NCNN_BENCHMARK
            double start = get_current_time();
            int ret = layer->forward_inplace(bottom_top_blob, opt);
            double end = get_current_time();
            benchmark(layer, bottom_top_blob, bottom_top_blob, start, end);
#else
            int ret = layer->forward_inplace_mat((struct _Layer*)layer, bottom_top_blob, opt);
#endif // NCNN_BENCHMARK
            if (ret != 0)
                return ret;

            // store top blob
            // blob_mats[top_blob_index] = bottom_top_blob;
            Mat *pMat = vector_get_data(blob_mats, top_blob_index);
            Mat_assignment(pMat, bottom_top_blob);
        } else {
            Mat top_blob = Mat_default_init();
#if NCNN_BENCHMARK
            double start = get_current_time();
            int ret = layer->forward(bottom_blob, top_blob, opt);
            double end = get_current_time();
            benchmark(layer, bottom_blob, top_blob, start, end);
#else
            int ret = layer->forward_mat((struct _Layer*)layer, &bottom_blob, &top_blob, opt);
#endif // NCNN_BENCHMARK
            if (ret != 0)
                return ret;

            // store top blob
            // blob_mats[top_blob_index] = top_blob;
            Mat *pMat = vector_get_data(blob_mats, top_blob_index);
            Mat_assignment(pMat, &top_blob);
            Mat_release(&top_blob);
        }
        Mat_release(&bottom_blob);
    } else {
        // load bottom blobs
        // std::vector<Mat> bottom_blobs(layer->bottoms.size());
        int layer_bottoms_size = vector_get_num(layer->bottoms);
        vector *bottom_blobs = vector_create(sizeof(Mat), Mat_init, Mat_deinit);
        vector_resize(bottom_blobs, layer_bottoms_size);

        // for (size_t i=0; i<layer->bottoms.size(); i++)
        for (size_t i = 0; i < layer_bottoms_size; i++) {
            // int bottom_blob_index = layer->bottoms[i];
            int bottom_blob_index = *((int *)vector_get_data(layer->bottoms, i));
            // if (blob_mats[bottom_blob_index].dims == 0)
            Mat *p_blob_mat = (Mat *)vector_get_data(blob_mats, bottom_blob_index);
            if (p_blob_mat->dims == 0) {
                // int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, opt);
                Blob *p_blob = (Blob *)vector_get_data(net->blobs, bottom_blob_index);
                int ret = Net_forward_layer(net, p_blob->producer, blob_mats, opt);
                if (ret != 0)
			    {
			        vector_release(bottom_blobs);
                    return ret;
			    }
            }

            // bottom_blobs[i] = blob_mats[bottom_blob_index];
            {
                Mat *pMat1 = (Mat*)vector_get_data(blob_mats, bottom_blob_index);
                Mat *pMat2 = (Mat*)vector_get_data(bottom_blobs, i);
                Mat_assignment(pMat2, pMat1);
            }
            // if (opt->lightmode)
            if (opt->lightmode) {
                // delete after taken in light mode
                // blob_mats[bottom_blob_index].release();
                Mat *pMat = (Mat*)vector_get_data(blob_mats, bottom_blob_index);
                Mat_release(pMat);
                // deep copy for inplace forward if data is shared
                // if (layer->support_inplace && *bottom_blobs[i].refcount != 1)
                Mat *p_bottom_blob = ((Mat *)vector_get_data(bottom_blobs, i));
                if (layer->support_inplace && *(p_bottom_blob->refcount) != 1) {
                    // bottom_blobs[i] = bottom_blobs[i].clone();
                    Mat mat_clone = Mat_clone(p_bottom_blob, 0);
                    Mat *pMat = vector_get_data(bottom_blobs, i);
                    Mat_assignment(pMat, &mat_clone);
                    Mat_release(&mat_clone);
                }
            }

            // if (opt->use_packing_layout)
            // {
            //     int elempack = layer->support_packing ? 4 : 1;

            //     Mat bottom_blob_packed;
            //     convert_packing(bottom_blobs[i], bottom_blob_packed, elempack, opt);
            //     bottom_blobs[i] = bottom_blob_packed;
            // }
        }

        // forward
        // if (opt->lightmode && layer->support_inplace)
        if (opt->lightmode && layer->support_inplace) {
            // std::vector<Mat>& bottom_top_blobs = bottom_blobs;
            vector *bottom_top_blobs = bottom_blobs;
#if NCNN_BENCHMARK
            double start = get_current_time();
            int ret = layer->forward_inplace((struct _Layer*)layer, bottom_top_blobs, opt);
            double end = get_current_time();
            benchmark(layer, start, end);
#else
            int ret = layer->forward_inplace_vector((struct _Layer*)layer, bottom_top_blobs, opt);
#endif // NCNN_BENCHMARK
            if (ret != 0)
			{
			    vector_release(bottom_blobs);
                return ret;
			}

            // store top blobs
            // for (size_t i=0; i<layer->tops.size(); i++)
            for (size_t i = 0; i < vector_get_num(layer->tops); i++) {
                // int top_blob_index = layer->tops[i];
                int top_blob_index = *((int *)vector_get_data(layer->tops, i));
                // blob_mats[top_blob_index] = bottom_top_blobs[i];
                Mat* pMat = (Mat*)vector_get_data(bottom_top_blobs, i);
                vector_set_data(blob_mats, top_blob_index, pMat);
            }
        } else {
            // std::vector<Mat> top_blobs(layer->tops.size());
            int layer_tops_size = vector_get_num(layer->tops);
            vector *top_blobs = vector_create(sizeof(Mat), Mat_init, Mat_deinit);
            vector_resize(top_blobs, layer_tops_size);
#if NCNN_BENCHMARK
            double start = get_current_time();
            int ret = layer->forward(bottom_blobs, top_blobs, opt);
            double end = get_current_time();
            benchmark(layer, start, end);
#else
            int ret = layer->forward_vector((struct _Layer*)layer, bottom_blobs, top_blobs, opt);
#endif // NCNN_BENCHMARK
            if (ret != 0)
			{
			    vector_release(top_blobs);
			    vector_release(bottom_blobs);
                return ret;
			}

            // store top blobs
            // for (size_t i=0; i<layer->tops.size(); i++)
            for (size_t i = 0; i < vector_get_num(layer->tops); i++) {
                // int top_blob_index = layer->tops[i];
                int top_blob_index = *((int *)vector_get_data(layer->tops, i));
                // blob_mats[top_blob_index] = top_blobs[i];
                Mat* pMat = (Mat*)vector_get_data(top_blobs, i);
                vector_set_data(blob_mats, top_blob_index, pMat);
                Mat_addref(pMat);
            }
			vector_release(top_blobs);

        }
		vector_release(bottom_blobs);
    }

    //     fprintf(stderr, "forward_layer %d %s done\n", layer_index, layer->name.c_str());
    //     const Mat& blob = blob_mats[layer->tops[0]];
    //     fprintf(stderr, "[%-2d %-16s %-16s]  %d    blobs count = %-3d   size = %-3d x %-3d\n", layer_index,
    //     layer->type.c_str(), layer->name.c_str(), layer->tops[0], blob.c, blob.h, blob.w);

    return 0;
}

void Extractor_init(Extractor *ex, const Net *_net, int blob_count) //: net(_net)
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    ex->net = _net;
    // blob_mats.resize(blob_count);
    ex->blob_mats = vector_create(sizeof(Mat), Mat_init, Mat_deinit);
    vector_resize(ex->blob_mats, blob_count);
    ex->opt = _net->opt;
}
void Extractor_deinit(Extractor *ex) {

	vector_release(ex->blob_mats);
}

void Extractor_set_light_mode(Extractor *ex, bool enable) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // opt.lightmode = enable;
    ex->opt.lightmode = enable;
    return;
}

void Extractor_set_num_threads(Extractor *ex, int num_threads) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // opt.num_threads = num_threads;
    ex->opt.num_threads = num_threads;
}

void Extractor_set_blob_allocator(Extractor *ex, Allocator *allocator) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    ex->opt.blob_allocator = allocator;
}

void Extractor_set_workspace_allocator(Extractor *ex, Allocator *allocator) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    ex->opt.workspace_allocator = allocator;
}

#if NCNN_STRING
int Extractor_input_blob_name(Extractor *ex, const char *blob_name, const Mat *in) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int blob_index = Net_find_blob_index_by_name(ex->net, blob_name);
    if (blob_index == -1)
        return -1;

    return Extractor_input_blob_index(ex, blob_index, in);
}

int Extractor_extract_blob_name(Extractor *ex, const char *blob_name, Mat **feat) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int blob_index = Net_find_blob_index_by_name(ex->net, blob_name);
    if (blob_index == -1)
        return -1;

    return Extractor_extract_blob_index(ex, blob_index, feat);
}
#endif // NCNN_STRING

int Extractor_input_blob_index(Extractor *ex, int blob_index, const Mat *in) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // if (blob_index < 0 || blob_index >= (int)blob_mats.size())
    if (blob_index < 0 || blob_index >= (int)vector_get_num(ex->blob_mats))

        return -1;
    // blob_mats[blob_index] = in;
    vector_set_data(ex->blob_mats, blob_index, in);
    Mat_addref(in);

    return 0;
}

int Extractor_extract_blob_index(Extractor *ex, int blob_index, Mat **feat)
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    if (blob_index < 0 || blob_index >= (int)vector_get_num(ex->blob_mats))
        return -1;
    int ret = 0;
    int dims = ((Mat*)vector_get_data(ex->blob_mats, blob_index))->dims;
    if (dims == 0) {
        Blob *blob = (Blob*)vector_get_data(ex->net->blobs, blob_index);
        int layer_index = blob->producer;
        ret = Net_forward_layer(ex->net, layer_index, ex->blob_mats, &(ex->opt));
    }
    *feat = (Mat*)vector_get_data(ex->blob_mats, blob_index);

    // if (opt->use_packing_layout)
    // {
    //     Mat bottom_blob_unpacked;
    //     convert_packing(feat, bottom_blob_unpacked, 1, opt);
    //     feat = bottom_blob_unpacked;
    // }

    return ret;
}

int Extractor_init_index(Extractor *ex, int blob_index, Mat *feat) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // if (blob_index < 0 || blob_index >= (int)blob_mats.size())
    if (blob_index < 0 || blob_index >= (int)vector_get_num(ex->blob_mats))
        return -1;

    int ret = 0;

    // if (blob_mats[blob_index].dims == 0)
    Mat *p_blob_index = vector_get_data(ex->blob_mats, blob_index);
    if (p_blob_index->dims == 0) {
        // int layer_index = net->blobs[blob_index].producer;
        Blob *pblob = vector_get_data(ex->net->blobs, blob_index);
        int layer_index = pblob->producer;
    }

    // feat = blob_mats[blob_index];
    memcpy(feat, p_blob_index, sizeof(Mat));

    // if (opt->use_packing_layout)
    // {
    //     Mat bottom_blob_unpacked;
    //     convert_packing(feat, bottom_blob_unpacked, 1, opt);
    //     feat = bottom_blob_unpacked;
    // }

    return ret;
}