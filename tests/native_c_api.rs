use core::mem::{align_of, offset_of, size_of};
use om_file_format_core::{
    c_api, OmDecoder_t, OmEncoder_t, OmHeaderV1_t, OmHeaderV3_t, OmTrailer_t, OmVariableArrayV3_t,
    OmVariableV3_t,
};

#[test]
fn c_layout_contract_and_active_symbols_remain_available() {
    assert_eq!(size_of::<OmHeaderV1_t>(), 40);
    assert_eq!(align_of::<OmHeaderV1_t>(), 8);
    assert_eq!(offset_of!(OmHeaderV1_t, dim0), 8);
    assert_eq!(offset_of!(OmHeaderV1_t, chunk1), 32);
    assert_eq!(size_of::<OmHeaderV3_t>(), 3);
    assert_eq!(size_of::<OmVariableV3_t>(), 8);
    assert_eq!(size_of::<OmVariableArrayV3_t>(), 40);
    assert_eq!(size_of::<OmTrailer_t>(), 24);
    assert!(size_of::<OmEncoder_t>() > 0);
    assert!(size_of::<OmDecoder_t>() > 0);

    let _: unsafe extern "C" fn(*mut core::ffi::c_void) = c_api::om_header_write;
    let _: unsafe extern "C" fn(*mut core::ffi::c_void, u64, u64) = c_api::om_trailer_write;
    let _ = c_api::om_encoder_init as *const ();
    let _ = c_api::om_encoder_compress_chunk as *const ();
    let _ = c_api::om_decoder_init as *const ();
    let _ = c_api::om_decoder_decode_chunks as *const ();
    let _ = c_api::om_variable_init as *const ();
    let _ = c_api::om_variable_validate as *const ();
}
