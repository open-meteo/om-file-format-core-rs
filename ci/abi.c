#include "om_file_format.h"
#include <assert.h>

int main(void) {
    assert(sizeof(OmDecoder_t) == om_decoder_size());
    assert(sizeof(OmEncoder_t) == 40);
    assert(sizeof(OmError_t) == 4);
    assert(offsetof(OmEncoder_t, data_type) == 32);
    const uint64_t shape[] = {3, 5}, chunk[] = {2, 2};
    OmEncoder_t encoder = {0};
    assert(om_encoder_init(&encoder, 1, 0, COMPRESSION_FPX_XOR2D,
                           DATA_TYPE_FLOAT_ARRAY, shape, chunk, 2) == ERROR_OK);
    assert(encoder.dimensions == shape && encoder.chunks == chunk);
    assert(encoder.bytes_per_element == sizeof(float));
    assert(om_encoder_count_chunks(&encoder) == 6);
    uint64_t count = 0;
    assert(om_encoder_count_nan_chunks(&encoder, shape, 2, 0, &count) == ERROR_OK);
    assert(count == 6);
    // Raw request planning also works before the element type is known.
    const uint64_t dims[] = {2}, chunks[] = {1}, start[] = {0};
    const uint64_t offsets[] = {100, 100, 105};
    uint8_t lut[512] = {0};
    uint64_t size = om_encoder_compress_lut(offsets, 3, lut, sizeof lut);
    assert(size > 0 && size <= sizeof lut);
    OmDecoder_t decoder = {0};
    decoder.dimensions_count = 1;
    decoder.dimensions = decoder.read_count = dims;
    decoder.chunks = chunks;
    decoder.read_offset = start;
    decoder.number_of_chunks = 2;
    decoder.lut_chunk_length = size;
    decoder.io_size_max = decoder.io_size_merge = 4096;
    OmDecoder_indexRead_t index;
    OmDecoder_dataRead_t read;
    OmError_t error = ERROR_OK;
    om_decoder_init_index_read(&decoder, &index);
    assert(om_decoder_next_index_read(&decoder, &index));
    om_decoder_init_data_read(&read, &index);
    assert(om_decoder_next_data_read(&decoder, &read, lut, size, &error));
    assert(read.offset == 100 && read.count == 0 && read.chunkIndex.upperBound == 1);
    assert(om_decoder_next_data_read(&decoder, &read, lut, size, &error));
    assert(read.offset == 100 && read.count == 5 && read.chunkIndex.upperBound == 2);
    assert(!om_decoder_next_data_read(&decoder, &read, lut, size, &error));
    assert(error == ERROR_OK);
    return 0;
}
