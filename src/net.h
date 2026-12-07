#ifndef NCNN_NET_H
#define NCNN_NET_H

#include "vector.h"
#include <stdio.h>
#include "platform.h"
#include "blob.h"
#include "layer.h"
#include "mat.h"
#include "option.h"

typedef struct _Net {
    // option can be changed before loading
    Option opt;
    vector* blobs; // Blob
    vector* layers; // Layer *
    vector* custom_layer_registry;
} Net;
typedef struct _Extractor {
    const Net *net;
    vector *blob_mats; // Mat
    Option opt;
} Extractor;
// empty init
void Net_init(Net *net);
// clear and destroy
void Net_deinit(Net *net);
#if NCNN_STRING
// register custom layer by layer type name
// return 0 if success
int Net_register_custom_layer_type(Net *net, const char *type, layer_creator_func creator);
#endif // NCNN_STRING
// register custom layer by layer type
// return 0 if success
int Net_register_custom_layer_index(Net *net, int index, layer_creator_func creator);

#if NCNN_STDIO
#if NCNN_STRING
// load network structure from plain param file
// return 0 if success
int Net_load_param_file(Net *net, FILE *fp);
int Net_load_param_protopath(Net *net, const char *protopath);
int Net_load_param_mem(Net *net, const char *mem);
#endif // NCNN_STRING
// load network structure from binary param file
// return 0 if success
int Net_load_param_bin_file(Net *net, FILE *fp);
int Net_load_param_bin_protopath(Net *net, const char *protopath);

// load network weight data from model file
// return 0 if success
int Net_load_model_file(Net *net, FILE *fp);
int Net_load_model_modelpath(Net *net, const char *modelpath);
#endif // NCNN_STDIO

// load network structure from external memory
// memory pointer must be 32-bit aligned
// return bytes consumed
int Net_load_param(Net *net, const unsigned char *mem);

// reference network weight data from external memory
// weight data is not copied but referenced
// so external memory should be retained when used
// memory pointer must be 32-bit aligned
// return bytes consumed
int Net_load_model(Net *net, const unsigned char *mem);

// unload network structure and weight data
void Net_clear(Net *net);

// construct an Extractor from network
Extractor Net_create_extractor(Net *net);

// parse the structure of network
// fuse int8 op dequantize and quantize by requantize
int Net_fuse_network(Net *net);

#if NCNN_STRING
int Net_find_blob_index_by_name(const Net *net, const char *name);
int Net_find_layer_index_by_name(const Net *net, const char *name);
int Net_custom_layer_to_index(Net *net, const char *type);
Layer *Net_create_custom_layer_type(Net *net, const char *type);
#endif // NCNN_STRING
Layer *Net_create_custom_layer_index(Net *net, int index);
int Net_forward_layer(const Net *net, int layer_index, vector *blob_mats, Option *opt);

// enable light mode
// intermediate blob will be recycled when enabled
// enabled by default
void Extractor_set_light_mode(Extractor *ex, bool enable);

// set thread count for this extractor
// this will overwrite the global setting
// default count is system depended
void Extractor_set_num_threads(Extractor *ex, int num_threads);

// set blob memory allocator
void Extractor_set_blob_allocator(Extractor *ex, Allocator *allocator);

// set workspace memory allocator
void Extractor_set_workspace_allocator(Extractor *ex, Allocator *allocator);

#if NCNN_STRING
// set input by blob name
// return 0 if success
int Extractor_input_blob_name(Extractor *ex, const char *blob_name, const Mat *in);

// get result by blob name
// return 0 if success
int Extractor_extract_blob_name(Extractor *ex, const char *blob_name, Mat **feat);
#endif // NCNN_STRING

// set input by blob index
// return 0 if success
int Extractor_input_blob_index(Extractor *ex, int blob_index, const Mat *in);

// get result by blob index
// return 0 if success
int Extractor_extract_blob_index(Extractor *ex, int blob_index, Mat **feat);

// protected:
// friend Extractor Net::create_extractor() const;
void Extractor_init(Extractor *ex, const Net *net, int blob_count);
void Extractor_deinit(Extractor *ex);
#endif // NCNN_NET_H
