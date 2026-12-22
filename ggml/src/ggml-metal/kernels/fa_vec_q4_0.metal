#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk32_dv32")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 32, 32, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk32_dv32_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 32, 32, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk32_dv32_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 32, 32, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64_q1_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64_q2_ne2")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64_q4_ne2")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk64_dv64_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 64, 64, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv96_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 96, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv96_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 96, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv64")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 64, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv64_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 64, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk96_dv64_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 96, 64, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 128, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv96")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 96, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv96_q2_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 96, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk128_dv96_q4_ne4")]]   kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 128, 96, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv192_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 192, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk192_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 192, 128, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk256_dv256_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 256, 256, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk320_dv256_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 320, 256, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk512_dv512_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 512, 512, 4, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_q4_0_dk576_dv512_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES,     block_q4_0, 8, dequantize_q4_0_t4, block_q4_0,  8, dequantize_q4_0_t4, 576, 512, 4, 4>;

// Patch 0086: Grouped-Row 8:1 GQA FlashAttention MMA kernel for Q4_0 KV (DK=DV=256, ne01=1, nwg=1).
// Packs all 8 GQA query heads sharing 1 KV head into a single threadgroup's 8x256 Q tile so each Q4_0 K/V
// row and sparse row-list entry is loaded & dequantized once (8x less K/V work) and computed via 8x8 MMA.
// Grid: (1, ne12, ne03), Threadgroup: (32, 4, 1) = 128 threads, 9,312 B TG SRAM, O kept 100% in registers.
kernel void kernel_flash_attn_ext_gqa8_q4_0_dk256_dv256(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        device const char * idx,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) pad;
    constexpr short DK  = 256;
    constexpr short DV  = 256;
    constexpr short DK4 = DK / 4; // 64
    constexpr short DV4 = DV / 4; // 64
    constexpr short G   = 8;
    constexpr short C   = 32;

    const short  tiitg    = sgitg * 32 + tiisg;
    const ushort iq3      = tgpig.z;
    const ushort ikv2     = tgpig.y;
    const ushort iq2_base = ikv2 * G;

    // Compact TG SRAM layout (9,312 B < 10 KiB):
    //   sq  [8 * 256] half  = 4096 B
    //   skv [4 * 8 * 64] half = 4096 B (1 KiB private 8x64 K/V scratch per SG)
    //   ss  [8 * 32]  float = 1024 B
    //   M_s[8] + S_s[8] + ms_s[8] float = 96 B
    threadgroup half    * sq     = shmem_f16;
    threadgroup half4   * sq4    = (threadgroup half4 *) sq;
    threadgroup half    * skv    = sq + G * DK;
    threadgroup half    * skv_sg = skv + sgitg * (8 * 64);
    threadgroup half4x4 * skv_sg4x4 = (threadgroup half4x4 *) skv_sg;
    threadgroup float   * ss     = (threadgroup float *) (skv + 4 * 8 * 64);
    threadgroup float   * M_s    = ss + G * C;
    threadgroup float   * S_s    = M_s + G;
    threadgroup float   * ms_s   = S_s + G;

    // Portable 1-time discovery of which row (0..7) this lane's two simdgroup_float8x8 elements belong to
    if (tiitg < 64) {
        ss[tiitg] = (float) (tiitg >> 3);
    }
    if (tiitg < G) {
        M_s[tiitg]  = -FLT_MAX / 2;
        S_s[tiitg]  = 0.0f;
        ms_s[tiitg] = 1.0f;
    }

    // Cooperatively load all 8 GQA query heads [8 x 256] into sq (512 half4s -> 4 half4s per thread)
    for (short h = sgitg * 2; h < sgitg * 2 + 2; ++h) {
        device const float4 * q4 = (device const float4 *) (q + (iq2_base + h) * args.nb02 + iq3 * args.nb03);
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const short col4 = i * 32 + tiisg;
            sq4[h * DK4 + col4] = (half4) q4[col4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 row_probe;
    simdgroup_load(row_probe, ss, 8, 0, false);
    const short my_row0 = (short) row_probe.thread_elements()[0];
    const short my_row1 = (short) row_probe.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short ikv3 = iq3 / (args.ne03 / args.ne_12_3);
    device const char * k_base = k + ikv2 * args.nb12 + ikv3 * args.nb13;
    device const char * v_base = v + ikv2 * args.nb22 + ikv3 * args.nb23;

    device const half * pm_base = FC_flash_attn_ext_vec_has_mask
        ? (device const half *) (mask + (iq3 % args.ne33) * args.nb33)
        : nullptr;
    device const int * rows_list = FC_flash_attn_ext_vec_has_rows
        ? (device const int *) idx + (int64_t) (iq3 % args.ne33) * args.ne11
        : nullptr;

    // 8x64 output slab per SG (4 SGs x 64 = DV=256), kept 100% in registers across all KV blocks
    simdgroup_float8x8 lo[8];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        lo[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const short r_loc  = tiisg >> 2; // 0..7
    const short hb_loc = tiisg &  3; // 0..3 (4 x 16 = 64 elems)
    const short v_blk0 = sgitg * 2;  // 2 block_q4_0 per SG (64 cols of DV=256)

    for (int ic = 0; ic < args.ne11; ic += C) {
        const half m_val = FC_flash_attn_ext_vec_has_mask ? pm_base[ic + tiisg] : (half) 0.0h;
        if (FC_flash_attn_ext_vec_has_mask && simd_max(m_val) <= -MAXHALF) {
            continue;
        }

        // ---- [1] Q @ K^T: each SG owns 8 KV rows (sgitg*8 + 0..7) across all 8 GQA heads ----
        const int row_k = FC_flash_attn_ext_vec_has_rows
            ? rows_list[ic + sgitg * 8 + r_loc]
            : (ic + sgitg * 8 + r_loc);
        device const block_q4_0 * pk_row = (row_k >= 0)
            ? (device const block_q4_0 *) (k_base + (int64_t) row_k * args.nb11)
            : nullptr;

        simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short db = 0; db < 4; ++db) {
            half4x4 tmp;
            if (row_k >= 0) {
                dequantize_q4_0(pk_row + db * 2 + (hb_loc >> 1), hb_loc & 1, tmp);
            } else {
                tmp = half4x4(0);
            }
            skv_sg4x4[r_loc * 4 + hb_loc] = tmp;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short k8 = 0; k8 < 8; ++k8) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sq     + db * 64 + k8 * 8, DK, 0, false);
                simdgroup_load(mk, skv_sg +           k8 * 8, 64, 0, true);
                simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(mqk, ss + sgitg * 8, C, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [2] Online Softmax: each SG handles 2 GQA heads across C=32 lanes ----
        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            const short h = sgitg * 2 + hh;
            const float s_val = fma(ss[h * C + tiisg], args.scale, (float) m_val);
            const float m_old = M_s[h];
            const float m_new = simd_max(max(m_old, s_val));
            const float ms    = exp(m_old - m_new);
            const float vs    = exp(s_val - m_new);
            const float s_sum = simd_sum(vs);

            ss[h * C + tiisg] = vs;
            if (tiisg == 0) {
                M_s[h]  = m_new;
                S_s[h]  = S_s[h] * ms + s_sum;
                ms_s[h] = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [3] Rescale O in registers + O += P @ V (each SG owns 64 cols of DV=256!) ----
        const float ms0 = ms_s[my_row0];
        const float ms1 = ms_s[my_row1];
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            lo[j].thread_elements()[0] *= ms0;
            lo[j].thread_elements()[1] *= ms1;
        }

        FOR_UNROLL (short cc = 0; cc < 4; ++cc) {
            const int row_v = FC_flash_attn_ext_vec_has_rows
                ? rows_list[ic + cc * 8 + r_loc]
                : (ic + cc * 8 + r_loc);
            half4x4 tmp;
            if (row_v >= 0) {
                device const block_q4_0 * pv_row = (device const block_q4_0 *) (v_base + (int64_t) row_v * args.nb21);
                dequantize_q4_0(pv_row + v_blk0 + (hb_loc >> 1), hb_loc & 1, tmp);
            } else {
                tmp = half4x4(0);
            }
            skv_sg4x4[r_loc * 4 + hb_loc] = tmp;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 vs;
            simdgroup_load(vs, ss + cc * 8, C, 0, false);

            FOR_UNROLL (short j = 0; j < 8; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, skv_sg + j * 8, 64, 0, false);
                simdgroup_multiply_accumulate(lo[j], vs, mv, lo[j]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Optional attention sinks per GQA head
    if (FC_flash_attn_ext_vec_has_sinks) {
        if (tiitg < G) {
            const float m_old = M_s[tiitg];
            const float sink  = ((device const float *) sinks)[iq2_base + tiitg];
            const float m_new = max(m_old, sink);
            const float ms    = exp(m_old - m_new);
            const float vs    = exp(sink  - m_new);
            M_s[tiitg]  = m_new;
            S_s[tiitg]  = S_s[tiitg] * ms + vs;
            ms_s[tiitg] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ms0 = ms_s[my_row0];
        const float ms1 = ms_s[my_row1];
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            lo[j].thread_elements()[0] *= ms0;
            lo[j].thread_elements()[1] *= ms1;
        }
    }

    // Final 1/S rescale in registers, stage into dead sq+skv (8192 B = 4 * 8 * 64 floats), coalesced float4 store!
    const float inv_s0 = S_s[my_row0] == 0.0f ? 0.0f : 1.0f / S_s[my_row0];
    const float inv_s1 = S_s[my_row1] == 0.0f ? 0.0f : 1.0f / S_s[my_row1];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        lo[j].thread_elements()[0] *= inv_s0;
        lo[j].thread_elements()[1] *= inv_s1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float  * so_sg  = (threadgroup float  *) sq + sgitg * (G * 64);
    threadgroup float4 * so_sg4 = (threadgroup float4 *) so_sg;
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        simdgroup_store(lo[j], so_sg + j * 8, 64, 0, false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device float4 * dst4 = (device float4 *) dst;
    const int64_t base_rid = (int64_t) iq3 * args.ne2 * args.ne1 + iq2_base;
    // 32 lanes: 2 heads at a time x 16 float4s (64 floats) per head -> 4 iterations = all 8 heads!
    const short h_off  = tiisg >> 4; // 0 or 1
    const short col4_l = tiisg & 15; // 0..15 (16 float4s = 64 floats)
    FOR_UNROLL (short h2 = 0; h2 < 4; ++h2) {
        const short h = h2 * 2 + h_off;
        dst4[(base_rid + h) * DV4 + sgitg * 16 + col4_l] = so_sg4[h * 16 + col4_l];
    }
}

#undef FA_TYPES

