//! The names a compression session would be configured with. No encoder
//! exists here - see `unsupported` - but building the request works.

pub(crate) const KEYS: &[(&str, &str)] = &[
    (
        "_kVTCompressionPropertyKey_CalculateMeanSquaredError",
        "CalculateMeanSquaredError",
    ),
    ("_kVTSampleAttachmentKey_QualityMetrics", "QualityMetrics"),
    (
        "_kVTSampleAttachmentQualityMetricsKey_ChromaBlueMeanSquaredError",
        "ChromaBlueMeanSquaredError",
    ),
    (
        "_kVTSampleAttachmentQualityMetricsKey_ChromaRedMeanSquaredError",
        "ChromaRedMeanSquaredError",
    ),
    (
        "_kVTSampleAttachmentQualityMetricsKey_LumaMeanSquaredError",
        "LumaMeanSquaredError",
    ),
    (
        "_kVTCompressionPropertyKey_AllowFrameReordering",
        "AllowFrameReordering",
    ),
    (
        "_kVTCompressionPropertyKey_AverageBitRate",
        "AverageBitRate",
    ),
    (
        "_kVTCompressionPropertyKey_MaxKeyFrameInterval",
        "MaxKeyFrameInterval",
    ),
    ("_kVTCompressionPropertyKey_RealTime", "RealTime"),
    (
        "_kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder",
        "UsingHardwareAcceleratedVideoEncoder",
    ),
    ("_kVTVideoEncoderList_CodecType", "CodecType"),
    // Encoder properties and profiles.
    (
        "_kVTCompressionPropertyKey_BaseLayerFrameRateFraction",
        "BaseLayerFrameRateFraction",
    ),
    (
        "_kVTCompressionPropertyKey_ColorPrimaries",
        "ColorPrimaries",
    ),
    (
        "_kVTCompressionPropertyKey_ContentLightLevelInfo",
        "ContentLightLevelInfo",
    ),
    (
        "_kVTCompressionPropertyKey_DataRateLimits",
        "DataRateLimits",
    ),
    ("_kVTCompressionPropertyKey_EncoderID", "EncoderID"),
    (
        "_kVTCompressionPropertyKey_ExpectedFrameRate",
        "ExpectedFrameRate",
    ),
    (
        "_kVTCompressionPropertyKey_HDRMetadataInsertionMode",
        "HDRMetadataInsertionMode",
    ),
    (
        "_kVTCompressionPropertyKey_MasteringDisplayColorVolume",
        "MasteringDisplayColorVolume",
    ),
    (
        "_kVTCompressionPropertyKey_MaxFrameDelayCount",
        "MaxFrameDelayCount",
    ),
    (
        "_kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration",
        "MaxKeyFrameIntervalDuration",
    ),
    (
        "_kVTCompressionPropertyKey_OutputBitDepth",
        "OutputBitDepth",
    ),
    (
        "_kVTCompressionPropertyKey_PixelTransferProperties",
        "PixelTransferProperties",
    ),
    ("_kVTCompressionPropertyKey_ProfileLevel", "ProfileLevel"),
    (
        "_kVTCompressionPropertyKey_ReferenceBufferCount",
        "ReferenceBufferCount",
    ),
    (
        "_kVTCompressionPropertyKey_TransferFunction",
        "TransferFunction",
    ),
    ("_kVTCompressionPropertyKey_YCbCrMatrix", "YCbCrMatrix"),
    ("_kVTEncodeFrameOptionKey_BaseFrameQP", "BaseFrameQP"),
    (
        "_kVTEncodeFrameOptionKey_ForceKeyFrame",
        "EncoderForceKeyframe",
    ),
    (
        "_kVTHDRMetadataInsertionMode_Auto",
        "HDRMetadataInsertionMode_Auto",
    ),
    ("_kVTPixelTransferPropertyKey_ScalingMode", "ScalingMode"),
    (
        "_kVTProfileLevel_H264_Baseline_AutoLevel",
        "H264_Baseline_AutoLevel",
    ),
    (
        "_kVTProfileLevel_H264_High_AutoLevel",
        "H264_High_AutoLevel",
    ),
    (
        "_kVTProfileLevel_H264_Main_AutoLevel",
        "H264_Main_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main10_AutoLevel",
        "HEVC_Main10_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main42210_AutoLevel",
        "HEVC_Main42210_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main_AutoLevel",
        "HEVC_Main_AutoLevel",
    ),
    (
        "_kVTScalingMode_CropSourceToCleanAperture",
        "CropSourceToCleanAperture",
    ),
    ("_kVTVideoEncoderList_EncoderID", "EncoderID"),
    ("_kVTVideoEncoderList_EncoderName", "EncoderName"),
    (
        "_kVTVideoEncoderList_IsHardwareAccelerated",
        "IsHardwareAccelerated",
    ),
    (
        "_kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder",
        "EnableHardwareAcceleratedVideoEncoder",
    ),
    (
        "_kVTVideoEncoderSpecification_EnableLowLatencyRateControl",
        "EnableLowLatencyRateControl",
    ),
    ("_kVTVideoEncoderSpecification_EncoderID", "EncoderID"),
    (
        "_kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder",
        "RequireHardwareAcceleratedVideoEncoder",
    ),
];
