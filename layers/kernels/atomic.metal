/*
Adapted from AtomicBot-ai/atomic-engine df989059ea612e9539ac6a7ffd9088f160b03146
engine/metal/src/poly/{basic,attention}.metal. See third_party/atomic-engine.
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 VecSzn and the PolyStrata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <metal_stdlib>
using namespace metal;
inline float block_sum(float v, threadgroup float* partial, uint tid, uint nt) {
    for (uint k = 16; k; k >>= 1) v += simd_shuffle_xor(v, k);
    if ((tid & 31) == 0) partial[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < nt / 32; ++i) sum += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

// Replace the native host's pointer tables with individual MPS buffer bindings.
// PyTorch binds Python integers as int64 and floats as float32.
kernel void poly_norm(device const float* input, device const float* weight,
                      device const float* bias, device float* output,
                      constant long& n, constant float& eps, constant long& centered,
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial[32];
    device const float* x = input + ulong(row) * n;
    device float* y = output + ulong(row) * n;
    float mean = 0;
    if (centered) {
        float s = 0;
        for (int i = tid; i < n; i += nt) s += x[i];
        mean = block_sum(s, partial, tid, nt) / float(n);
    }
    float ss = 0;
    for (int i = tid; i < n; i += nt) { float z = x[i] - mean; ss += z * z; }
    float inv = rsqrt(block_sum(ss, partial, tid, nt) / float(n) + eps);
    for (int i = tid; i < n; i += nt)
        y[i] = (x[i] - mean) * inv * weight[i] + (centered ? bias[i] : 0.0f);
}

// poly_elementwise kinds 5 and 6, unclipped packed gate/up projections.
kernel void poly_gate(device const float* projected, device float* out,
                      constant long& n, constant long& gelu, uint i [[thread_position_in_grid]]) {
    ulong at = (i / n) * 2 * n + i % n;
    float g = projected[at], u = projected[at+n];
    if (gelu) out[i] = 0.5f*g*(1.0f+precise::tanh(0.7978845608028654f*g*(1.0f+0.044715f*g*g)))*u;
    else out[i] = g/(1.0f+exp(-g))*u;
}

// poly_rope without the optional Q/K normalization. Radium resolves the frequency table.
kernel void poly_rope(device const float* x, device const float* freq, device float* y,
                      constant long& width, constant long& heads, constant long& length,
                      constant long& pairs, constant long& interleaved,
                      uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ulong base = ulong(head) * width;
    float pos = float((head / heads) % length);
    for (int j = lane; j < pairs; j += 32) {
        float theta = pos * freq[j];
        ulong a = base + (interleaved ? 2*j : j);
        ulong b = a + (interleaved ? 1 : pairs);
        float x0 = x[a], x1 = x[b];
        y[a] = x0*cos(theta) - x1*sin(theta);
        y[b] = x0*sin(theta) + x1*cos(theta);
    }
    for (int j = 2*pairs + lane; j < width; j += 32) y[base+j] = x[base+j];
}

// poly_attention, G_MAX=1 and one SIMD group. Causal window in [B,H,T,D].
// No quantized KV cache, split reduction, or ring buffer in Radium.
kernel void poly_attention(device const float* q, device const float* k, device const float* v,
                           device float* out, constant long& heads, constant long& kv,
                           constant long& length, constant long& dim, constant long& window,
                           uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ulong base = ulong(row) * dim;
    ulong kv_base = (row / length / (heads / kv)) * length * dim;
    float acc[8], query[8], maximum = -INFINITY, denom = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        query[d/32] = q[base+d];
        acc[d/32] = 0.0f;
    }
    float scale = rsqrt(float(dim));
    int last = int(row % length);
    for (int p = max(0, last + 1 - int(window)); p <= last; ++p) {
        ulong offset = kv_base + p*dim;
        float dot = 0.0f;
        for (int d = lane; d < dim; d += 32)
            dot = fma(query[d/32], k[offset+d], dot);
        dot = simd_sum(dot)*scale;
        float next = max(maximum, dot);
        float kp = exp(maximum-next), wt = exp(dot-next);
        denom = denom*kp+wt;
        maximum = next;
        for (int d = lane; d < dim; d += 32)
            acc[d/32] = fma(wt, v[offset+d], acc[d/32]*kp);
    }
    for (int d = lane; d < dim; d += 32) out[base+d] = acc[d/32]/denom;
}

// poly_route gate 4, no bias or pruning. Each SIMD lane owns up to 16 experts.
kernel void poly_route(device const float* logits, device float* weights, device int* ids,
                       constant long& experts, constant long& used,
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float pick[16];
    int per = (experts + 31)/32;
    for (int k = 0; k < per; ++k) {
        int e = lane + 32*k;
        pick[k] = e < experts ? max(logits[row*experts+e], -FLT_MAX) : -INFINITY;
    }
    float mine = -INFINITY;
    int my_id = 0;
    for (int j = 0; j < used; ++j) {
        float best = -INFINITY;
        int at = experts;
        for (int k = 0; k < per; ++k)
            if (pick[k] > best) { best = pick[k]; at = lane+32*k; }
        for (int o = 16; o; o >>= 1) {
            float b = simd_shuffle_xor(best, o);
            int id = simd_shuffle_xor(at, o);
            if (b > best || (b == best && id < at)) { best = b; at = id; }
        }
        if (int(lane) == at%32) pick[at/32] = -INFINITY;
        if (int(lane) == j) { mine = best; my_id = at; }
    }
    float mx = simd_max(mine);
    float w = exp(mine - mx);
    float total = simd_sum(w);
    if (lane < used) {
        ids[row*used+lane] = my_id;
        weights[row*used+lane] = w/total;
    }
}

// poly_likeliest, index only, with first-index tie breaking.
kernel void poly_likeliest(device const float* x, device int* out, constant long& n,
                           uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    x += row*n;
    float m = -INFINITY;
    for (int i = lane; i < n; i += 32) m = max(m, x[i]);
    m = simd_max(m);
    int at = n;
    for (int i = lane; i < n; i += 32) if (x[i] == m) at = min(at, i);
    at = simd_min(at);
    if (!lane) out[row] = at < n ? at : 0;
}

// poly_elementwise kind 7. Gather only the selected experts, so Radium
// does not need a dense routing tensor or a second copy of expert outputs.
kernel void poly_moe_sum(device const float* experts, device const float* weights,
                         device const int* ids, device float* out, constant long& count,
                         constant long& used, constant long& width, uint i [[thread_position_in_grid]]) {
    ulong row = i / width, col = i % width;
    float sum = 0;
    for (int k = 0; k < used; ++k) {
        ulong at = row*used+k;
        sum += weights[at] * experts[(row*count+ids[at])*width+col];
    }
    out[i] = sum;
}
