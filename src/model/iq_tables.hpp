// Codebooks and sign tables of the IQ2_S / IQ3_XXS / IQ3_S formats, shared
// by the dequantizers and the CPU dot kernels.
//
// kIq3xxsGrid / kIq3sGrid entries hold four byte magnitudes, kIq2sGrid
// entries eight (little-endian byte order = element order). kSignsIq2xs maps
// a 7-bit sign index to eight sign bits (the eighth is the parity of the
// first seven); kSigns64 expands the same patterns to 0xFF bytes.
#pragma once

#include <cstdint>

namespace fenrir::iq {

#include "model/iq_tables.inc"

}  // namespace fenrir::iq
