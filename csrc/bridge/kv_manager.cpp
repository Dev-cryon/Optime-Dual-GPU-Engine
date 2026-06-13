#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <stdexcept>
#include "vram_monitor.cpp"

// Optimus GPU Layer Offload
// KV Cache Manager - Pre-allocates static blocks to prevent VRAM fragmentation

struct KVCacheBlock {
    int layer_id;
    void* d_keys;
    void* d_values;
    bool is_spilled_to_ram;
};

class KVManager {
private:
    std::vector<KVCacheBlock> blocks_5060;
    std::vector<KVCacheBlock> blocks_2060;
    
    void* pool_5060;
    void* pool_2060;

    size_t max_context_length;
    size_t hidden_size;
    int num_kv_heads;

public:
    KVManager(size_t context_len, size_t hidden, int kv_heads) 
        : max_context_length(context_len), hidden_size(hidden), num_kv_heads(kv_heads),
          pool_5060(nullptr), pool_2060(nullptr) {}

    // Pre-allocates the entire required KV cache block on the specified device
    void pre_allocate_cache(int start_layer, int end_layer, int device_id) {
        cudaSetDevice(device_id);
        
        // Example sizing for FP16 keys/values
        size_t block_bytes = max_context_length * hidden_size * sizeof(half);
        int num_layers = end_layer - start_layer + 1;
        size_t total_alloc = block_bytes * 2 * num_layers;
        
        std::cout << "[KV Manager] Pre-allocating KV Cache for Layers " << start_layer 
                  << " to " << end_layer << " on Device " << device_id << std::endl;
        
        // ⚡ Bolt Optimization: Single contiguous allocation to prevent VRAM fragmentation
        // and reduce cudaMalloc overhead from O(N_layers) to O(1)
        void* pool_ptr = nullptr;
        cudaError_t err = cudaMalloc(&pool_ptr, total_alloc);

        if (err != cudaSuccess) {
            std::cerr << "[Fatal] KV Manager OOM during Pre-allocation! Device " << device_id << std::endl;
            throw std::runtime_error("KV Cache Pre-allocation Failed.");
        }

        if (device_id == 0) pool_5060 = pool_ptr;
        else pool_2060 = pool_ptr;

        char* current_ptr = static_cast<char*>(pool_ptr);

        for (int i = start_layer; i <= end_layer; ++i) {
            KVCacheBlock block;
            block.layer_id = i;
            block.is_spilled_to_ram = false;
            
            block.d_keys = current_ptr;
            current_ptr += block_bytes;
            
            block.d_values = current_ptr;
            current_ptr += block_bytes;
            
            if (device_id == 0) blocks_5060.push_back(block);
            else blocks_2060.push_back(block);
        }
        
        std::cout << "[KV Manager] Successfully reserved " << (total_alloc / (1024*1024)) << " MB of contiguous VRAM." << std::endl;
    }

    void free_cache() {
        if (pool_5060) {
            cudaSetDevice(0);
            cudaFree(pool_5060);
            pool_5060 = nullptr;
        }
        blocks_5060.clear();
        
        if (pool_2060) {
            cudaSetDevice(1);
            cudaFree(pool_2060);
            pool_2060 = nullptr;
        }
        blocks_2060.clear();
    }
};
