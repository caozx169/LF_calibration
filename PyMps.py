import ctypes as ct
import enum
from typing import Any
import cv2 as cv
from struct import unpack
import math
import numpy as np
import time
from numpy.lib.recfunctions import structured_to_unstructured
from typing import NamedTuple, Optional,List,Tuple
Mpsapi=ct.CDLL('C:/Program Files (x86)/MPSizectorS SDK V2.47/02_Binary/02_SizectorS_API/x64/MPSizectorS_API.dll')

#region CONST
MPSIZECTORS_API_VER=2.47
class MPSizectorS_ExpROIRegionShapeTypeEnum(enum.Enum):
    Rect=0
    Circle=1
class MPSizectorS_ExpROIRegionPropertyTypeEnum(enum.Enum):
    Negative=0
    Positive=1
class MPSizetorS_AntiLampFlickerModeTypeEnum(enum.Enum):
    Off=0
    HZ50=1
    HZ60=2
class MPSizetorS_PostProcessType(enum.Enum):
    RangCheck=0
    RemoveBuff=1
    Mend=2
    Filter=3
class MPSizectorS_LogMediaTypeEnum(enum.Enum):
    MPSizectorS_LogMediaType_Off=0
    MPSizectorS_LogMediaType_Console=1
    MPSizectorS_LogMediaType_File=2
    MPSizectorS_LogMediaType_CallBack=3
MPSizectorS_LogMediaType=ct.c_int
class MPSizectorS_MultiHeadConfigTypeEnum(enum.Enum):
    MPSizectorS_HeadConfigType_SingleHead=0
    MPSizectorS_HeadConfigType_TwoHead=1
    MPSizectorS_HeadConfigType_FourHead=2
MPSizectorS_MultiHeadConfigType=ct.c_int
class MPSizectorS_InterfaceTypeEnum(enum.Enum):
    NULL=0
    USB2_0=1
    USB3_0=2
MPSizectorS_InterfaceType=ct.c_int
class MPSizectorS_DataFormatTypeEnum(enum.Enum):
    浮点数点云=0
    定点数点云=1
    深度图=3
    简化的深度图=5
    灰度图=8
MPSizectorS_DataFormatType=ct.c_int
class MPSizectorS_TSNSourceTypeEnum(enum.Enum):
    MPSizectorS_TSNSourceType_SoftTrigger=ct.c_int(0)
    MPSizectorS_TSNSourceType_AutoTrigger=ct.c_int(1)
    MPSizectorS_TSNSourceType_HardTrigger=ct.c_int(2)
MPSizectorS_TSNSourceType=ct.c_int
class MPSizectorS_WorkingModeTypeEnum(enum.Enum):
    快速=0
    标准=1
    精准=2
    超准=3
    白照明=4
    无照明=5
    网格=6
    预测图=7
    MPSizectorS_WorkingModeType_3D_SuperFast=8
    MPSizectorS_WorkingModeType_3D_FastPrecision=9
    MPSizectorS_WorkingModeType_3D_SuperDynamic=10
MPSizectorS_WorkingModeType=ct.c_int
class MPSizectorS_TriggerSourceTypeEnum(enum.Enum):
    软触发=0
    连续=1
    MPSizectorS_TriggerSourceType_HardTrigger_I0=2
    MPSizectorS_TriggerSourceType_HardTrigger_I1=3
MPSizectorS_TriggerSourceType=ct.c_int
class MPSizectorS_ExposureModeTypeEnum(enum.Enum):
    MPSizectorS_ExposureModeType_Manual=0
    MPSizectorS_ExposureModeType_ManualRepeat=1
    MPSizectorS_ExposureModeType_AutoNHDR=2
    MPSizectorS_ExposureModeType_AutoPHDR=3
MPSizectorS_ExposureModeType=ct.c_int
class MPSizectorS_DataOutModeTypeEnum(enum.Enum):
    浮点数点云=0
    定点数点云=1
    深度图=3
    简化的深度图=5
MPSizectorS_DataOutModeType=ct.c_int
class MPSizectorS_TemperatureFeedBackStateTypeEnum(enum.Enum):
    MPSizectorS_TemperatureFeedBackStateType_InRange=0
    MPSizectorS_TemperatureFeedBackStateType_TooHigh=1
    MPSizectorS_TemperatureFeedBackStateType_TooLow=2
MPSizectorS_TemperatureFeedBackStateType=ct.c_int
class MPSizectorS_DeviceStateTypeEnum(enum.Enum):
    MPSizectorS_DeviceStateType_Disconnected=0
    MPSizectorS_DeviceStateType_UnderInit=1
    MPSizectorS_DeviceStateType_StandBy=2
    MPSizectorS_DeviceStateType_UnderExposure=3
    MPSizectorS_DeviceStateType_UnderTransfer=4
MPSizectorS_DeviceStateType=ct.c_int
class MPSizectorS_OutputPinModeTypeEnum(enum.Enum):
    MPSizectorS_OutputPinModeType_UserControlled=0
    MPSizectorS_OutputPinModeType_InitDone=1
    MPSizectorS_OutputPinModeType_UnderExposure=2
    MPSizectorS_OutputPinModeType_Busy=3
    MPSizectorS_OutputPinModeType_TriggerExternalExposure=4
MPSizectorS_OutputPinModeType=ct.c_int
#endregion
#region Struct
class MPSizectorS_CalibParamStructType(ct.Structure):
    _fields_=[
        ('CalibDate',ct.c_uint),
        ('CF1',ct.c_float),
        ('CF2',ct.c_float),
        ('CC1',ct.c_float),
        ('CC2',ct.c_float),
        ('CSx',ct.c_float),
        ('CSy',ct.c_float),
        ('CKappa',ct.c_float),
        ('CR00',ct.c_float),
        ('CR01',ct.c_float),
        ('CR02',ct.c_float),
        ('CR10',ct.c_float),
        ('CR11',ct.c_float),
        ('CR12',ct.c_float),
        ('CR20',ct.c_float),
        ('CR21',ct.c_float),
        ('CR22',ct.c_float),
        ('CT0',ct.c_float),
        ('CT1',ct.c_float),
        ('CT2',ct.c_float),
        ('PF1',ct.c_float*4),
        ('PF2',ct.c_float*4),
        ('PC1',ct.c_float*4),
        ('PC2',ct.c_float*4),
        ('PSx',ct.c_float*4),
        ('PSy',ct.c_float*4),
        ('PKappa',ct.c_float*4),
        ('PR00',ct.c_float*4),
        ('PR01',ct.c_float*4),
        ('PR02',ct.c_float*4),
        ('PR10',ct.c_float*4),
        ('PR11',ct.c_float*4),
        ('PR12',ct.c_float*4),
        ('PR20',ct.c_float*4),
        ('PR21',ct.c_float*4),
        ('PR22',ct.c_float*4),
        ('PT0',ct.c_float*4),
        ('PT1',ct.c_float*4),
        ('PT2',ct.c_float*4),
    ]
class MPSizectorS_RangeImage(ct.Structure):
    _fields_=[("ZRawData",ct.POINTER(ct.c_float)),
              ("RangeData",ct.POINTER(ct.c_ushort)),
              ("Textures",ct.POINTER(ct.c_ubyte)),
              ("Mask",ct.POINTER(ct.c_bool)),
              ("Width",ct.c_uint),
              ("Height",ct.c_uint),
              ("Xoffset",ct.c_float),
              ("Yoffset",ct.c_float),
              ("Zoffset",ct.c_float),
              ("PixelInterval",ct.c_float),
              ("ZInterval",ct.c_float)]
class MPSizectorS_TSNStructType(ct.Structure):
    _fields_=[("Source",MPSizectorS_TSNSourceType),
              ("SN",ct.c_uint)]
class MPSizectorS_DeviceInfoStructType(ct.Structure):
    _fields_=[("DeviceName",ct.c_wchar*32),
              ("DeviceNumber",ct.c_wchar*32),
              ("IsActive",ct.c_bool),
              ("HWVersion",ct.c_float),
              ("FWVersion",ct.c_float),
              ("MinSdkVersion",ct.c_float),
              ("SensorWidht",ct.c_uint),
              ("SensorHeight",ct.c_uint),
              ("SensorResloution",ct.c_uint),
              ("BinningPossibility",ct.c_bool),
              ("ExtenExporsurePossibility",ct.c_bool),
              ("MultiHeadConfig",MPSizectorS_MultiHeadConfigType),
              ("SensorBinningWidth",ct.c_uint),
              ("SensorBinningHeight",ct.c_uint),
              ("SensorBinningResolution",ct.c_uint),
              ("XMax",ct.c_float),
              ("YMax",ct.c_float),
              ("ZMax",ct.c_float),
              ("InterfaceType",MPSizectorS_InterfaceType)]
    DeviceName: List[ct.c_wchar]
    DeviceNumber: List[ct.c_wchar]
    IsActive: ct.c_bool
    HWVersion: ct.c_float
    FWVersion: ct.c_float
    MinSdkVersion: ct.c_float
    SensorWidth: ct.c_uint
    SensorHeight: ct.c_uint
    SensorResolution: ct.c_uint
    BinningPossibility: ct.c_bool
    ExtenExporsurePossibility: ct.c_bool
    MultiHeadConfig: MPSizectorS_MultiHeadConfigType
    SensorBinningWidth: ct.c_uint
    SensorBinningHeight: ct.c_uint
    SensorBinningResolution: ct.c_uint
    XMax: ct.c_float
    YMax: ct.c_float
    ZMax: ct.c_float
    InterfaceType: MPSizectorS_InterfaceType
class MPSizectorS_HeadPackDataInfoStructType(ct.Structure):
    _fields_=[("DataFormat",ct.c_int),
              ("DataNumber",ct.c_ubyte),
              ("DataTag",ct.c_ushort),
              ("XPixResolution",ct.c_ushort),
              ("YPixResolution",ct.c_ushort),
              ("DeviceTimeStamp",ct.c_uint),
              ("PCTimeStamp",ct.c_longlong),
              ("TSN",MPSizectorS_TSNStructType)]
    DataFormat: ct.c_int
    DataNumber: ct.c_ubyte
    DataTag: ct.c_ushort
    XPixResolution: ct.c_ushort
    YPixResolution: ct.c_ushort
    DeviceTimeStamp: ct.c_uint
    PCTimeStamp: ct.c_longlong
    TSN: MPSizectorS_TSNStructType
class MPSizectorS_BasicSettingsStructType(ct.Structure):
    _fields_=[("WorkingMode",MPSizectorS_WorkingModeType),
              ("HoldState",ct.c_bool),
              ("BinningState",ct.c_bool), #ROI使能
              ("RoiX0Rodio",ct.c_ubyte), #ROI X0
              ("RoiY0Rodio",ct.c_ubyte), #ROI Y0
              ("RoiWidhtRodio",ct.c_ubyte), #ROI 宽度
              ("RoiHeightRodio",ct.c_ubyte), #ROI 高度
              ("TriggerSource",MPSizectorS_TriggerSourceType)]
    WorkingMode: MPSizectorS_WorkingModeType
    HoldState: ct.c_bool
    BinningState: ct.c_bool
    RoiX0Rodio: ct.c_ubyte
    RoiY0Rodio: ct.c_ubyte
    RoiWidhtRodio: ct.c_ubyte
    RoiHeightRodio: ct.c_ubyte
    TriggerSource: MPSizectorS_TriggerSourceType
class MPSizectorS_ExposureBasicSettingStructType(ct.Structure):
    _fields_=[("ExposureMode",MPSizectorS_ExposureModeType),
              ("ExposureNum",ct.c_ubyte),
              ("AutoHDRPriority",ct.c_ubyte),
              ("AutoPHDRQuility",ct.c_ubyte)]
    ExposureMode: MPSizectorS_ExposureModeType
    ExposureNum: ct.c_ubyte
    AutoHDRPriority: ct.c_ubyte
    AutoPHDRQuility: ct.c_ubyte
class MPSizectorS_ExposureSettingsStructType(ct.Structure):
    _fields_=[("ExposureBasicSetting",MPSizectorS_ExposureBasicSettingStructType),
              ("UserGain",ct.c_ubyte),
              ("ExposureIntensity3D_1st",ct.c_float),
              ("ExposureIntensity3D_2st",ct.c_float),
              ("ExposureIntensity3D_3st",ct.c_float),
              ("ExposureIntensity2D",ct.c_float),
              ("MultiHeadExpoVarMode",ct.c_ubyte),
              ("MultiHeadExpoVarRatio",ct.c_ubyte)]
    ExposureBasicSetting: MPSizectorS_ExposureBasicSettingStructType
    UserGain: ct.c_ubyte
    ExposureIntensity3D_1st: ct.c_float
    ExposureIntensity3D_2st: ct.c_float
    ExposureIntensity3D_3st: ct.c_float
    ExposureIntensity2D: ct.c_float
    MultiHeadExpoVarMode: ct.c_ubyte
    MultiHeadExpoVarRatio: ct.c_ubyte
class MPSizectorS_ExternalExposureSettingsStructType(ct.Structure):
    _fields_=[("ExternalExposureEnable",ct.c_ubyte),
              ("ExternalExposureGain",ct.c_ushort),
              ("ExternalExposureTimeWhite_us",ct.c_ushort),
              ("ExternalExposureTimeRed_us",ct.c_ushort),
              ("ExternalExposureTimeGreen_us",ct.c_ushort),
              ("ExternalExposureTimeBlue_us",ct.c_ushort)]
    ExternalExposureEnable: ct.c_ubyte
    ExternalExposureGain: ct.c_ushort
    ExternalExposureTimeWhite_us: ct.c_ushort
    ExternalExposureTimeRed_us: ct.c_ushort
    ExternalExposureTimeGreen_us: ct.c_ushort
    ExternalExposureTimeBlue_us: ct.c_ushort
class MPSizectorS_AutoHDRResultStructType(ct.Structure):
    _fields_=[("IsUsingAutoHDRResult",ct.c_bool),
              ("ExposureNum",ct.c_ubyte),
              ("AutoHDR_ExposureIntensity3D_1st",ct.c_float),
              ("AutoHDR_ExposureIntensity3D_2st",ct.c_float),
              ("AutoHDR_ExposureIntensity3D_3st",ct.c_float),
              ("Score",ct.c_ubyte)]
    IsUsingAutoHDRResult: ct.c_bool
    ExposureNum: ct.c_ubyte
    AutoHDR_ExposureIntensity3D_1st: ct.c_float
    AutoHDR_ExposureIntensity3D_2st: ct.c_float
    AutoHDR_ExposureIntensity3D_3st: ct.c_float
    Score: ct.c_ubyte
class MPSizectorS_ReconstructionSettingsStructType(ct.Structure):
    _fields_=[("OverExposureFilterThreshold",ct.c_ubyte),
              ("ValidPointThreshold0",ct.c_byte),
              ("ValidPointThreshold1",ct.c_byte),
              ("BurrFilterThreshold0",ct.c_byte),
              ("BurrFilterThreshold1",ct.c_byte),
              ("PreProcessLoopNum",ct.c_byte),
              ("PreProcessThreshold",ct.c_byte)]
    OverExposureFilterThreshold: ct.c_ubyte
    ValidPointThreshold0: ct.c_byte
    ValidPointThreshold1: ct.c_byte
    BurrFilterThreshold0: ct.c_byte
    BurrFilterThreshold1: ct.c_byte
    PreProcessLoopNum: ct.c_byte
    PreProcessThreshold: ct.c_byte
class MPSizectorS_MultiHeadSettingsStructType(ct.Structure):
    _fields_=[("ProjectionMode",ct.c_byte),
              ("MergeParam0",ct.c_ubyte),
              ("MergeParam1",ct.c_ubyte),
              ("MergeParam2",ct.c_ubyte),
              ("MergeParamThresold",ct.c_ubyte)]
    ProjectionMode: ct.c_byte
    MergeParam0: ct.c_ubyte
    MergeParam1: ct.c_ubyte
    MergeParam2: ct.c_ubyte
    MergeParamThresold: ct.c_ubyte
class MPSizectorS_RTMatrixStructType(ct.Structure):
    _fields_=[("R00",ct.c_float),
              ("R01",ct.c_float),
              ("R02",ct.c_float),
              ("R10",ct.c_float),
              ("R11",ct.c_float),
              ("R12",ct.c_float),
              ("R20",ct.c_float),
              ("R21",ct.c_float),
              ("R22",ct.c_float),
              ("T0",ct.c_float),
              ("T1",ct.c_float),
              ("T2",ct.c_float)]
    R00: ct.c_float
    R01: ct.c_float
    R02: ct.c_float
    R10: ct.c_float
    R11: ct.c_float
    R12: ct.c_float
    R20: ct.c_float
    R21: ct.c_float
    R22: ct.c_float
    T0: ct.c_float
    T1: ct.c_float
    T2: ct.c_float
def mpsrtmat2string(mpsrt):
    return str(mpsrt.R00)+','+str(mpsrt.R01)+','+str(mpsrt.R02)+','+str(mpsrt.R10)+','+str(mpsrt.R11)+','+str(mpsrt.R12)+','+str(mpsrt.R20)+','+str(mpsrt.R21)+','+str(mpsrt.R22)+str(mpsrt.T0)+','+str(mpsrt.T1)+','+str(mpsrt.T2)
class MPSizectorS_PointScaleSettingStructType(ct.Structure):
    _fields_=[("X0Pos",ct.c_float),
              ("XIncrement",ct.c_float),
              ("XReserved",ct.c_float),
              ("Y0Pos",ct.c_float),
              ("YIncrement",ct.c_float),
              ("YReserved",ct.c_float),
              ("Z0Pos",ct.c_float),
              ("ZIncrement",ct.c_float)]
def mpspointscale2str(mpsps):
    return str(round(mpsps.X0Pos,3))+','+str(round(mpsps.XIncrement,3))+','+str(round(mpsps.Y0Pos,3))+','+str(round(mpsps.YIncrement,3))+','+str(round(mpsps.Z0Pos,3))+','+str(round(mpsps.ZIncrement,3))
class MPSizectorS_RangeCheckSettingStructType(ct.Structure):
    _fields_=[("UXMax",ct.c_float),
              ("UXMin",ct.c_float),
              ("UYMax",ct.c_float),
              ("UYMin",ct.c_float),
              ("UZMax",ct.c_float),
              ("UZMin",ct.c_float)]
def mpsrange2str(mpsrange):
    return [str(mpsrange.UXMax),str(mpsrange.UXMin),str(mpsrange.UYMax),str(mpsrange.UYMin),str(mpsrange.UZMax),str(mpsrange.UZMin)]
class MPSizectorS_PostProcessSettingsStructType(ct.Structure):
    _fields_=[("DataOutMode",MPSizectorS_DataOutModeType),
              ("UserRTMatrixEnableState",ct.c_bool),
              ("RTMatrix",MPSizectorS_RTMatrixStructType),
              ("PointScaleSetting",MPSizectorS_PointScaleSettingStructType),
              ("RangeCheckEnableState",ct.c_bool),
              ("RangeCheckSetting",MPSizectorS_RangeCheckSettingStructType)]
class MPSizectorS_GeneralSettingsStructType(ct.Structure):
    _fields_=[("AutoSleepEnableState",ct.c_bool),
              ("AutoSleepDelayMS",ct.c_ushort)]
class MPSizectorS_TemperatureFeedbackStructType(ct.Structure):
    _fields_=[("SensorValid",ct.c_bool),
              ("TempValueC",ct.c_byte),
              ("TemperatureFeedBacKState",MPSizectorS_TemperatureFeedBackStateType)]
class MPSizectorS_HeadDebugInfoStructType(ct.Structure):
    _fields_=[("ConnectionTimeMS",ct.c_uint),
              ("SnapCnt",ct.c_uint),
              ("TotalTransferRetryNum",ct.c_ushort),
              ("CurrentTransferRetryNum",ct.c_ushort),
              ("TotalCaptureRetryNum",ct.c_ushort),
              ("TempCore",MPSizectorS_TemperatureFeedbackStructType),
              ("Temp0",MPSizectorS_TemperatureFeedbackStructType),
              ("Temp1",MPSizectorS_TemperatureFeedbackStructType),
              ("Temp2",MPSizectorS_TemperatureFeedbackStructType),
              ("InitStates",ct.c_uint),
              ("EXTIOInput",ct.c_ubyte),
              ("SettingValidation",ct.c_bool)]
class MPSizectorS_DataPointFloat3DStruct(ct.Structure):
    _fields_=[("Gray",ct.c_ubyte),
              ("Mask",ct.c_ubyte),
              ('Reserved1',ct.c_ubyte),
              ('Reserved2',ct.c_ubyte),
              ("X",ct.c_float),
              ("Y",ct.c_float),
              ("Z",ct.c_float)]
    def __str__(self) -> str:
        return 'Gray:{},Mask:{},X:{:.3f},Y:{:.3f},Z:{:.3f}'.format(self.Gray,self.Mask,self.X,self.Y,self.Z)
    Gray: ct.c_ubyte
    Mask: ct.c_ubyte
    Reserved1: ct.c_ubyte
    Reserved2: ct.c_ubyte
    X: ct.c_float
    Y: ct.c_float
    Z: ct.c_float
class MPSizectorS_DataPointFix3DStruct(ct.Structure):
    _fields_=[("Gray",ct.c_ubyte),
              ("Mask",ct.c_ubyte),
              ("X",ct.c_ushort),
              ("Y",ct.c_ushort),
              ("Z",ct.c_ushort)]
class MPSizectorS_ColorDepthRangeStruct(ct.Structure):
    _fields_=[("Min",ct.c_float),
              ("Max",ct.c_float)]
class MPSizectorS_OutputPinSettingStructType(ct.Structure):
    _fields_=[('PinMode',ct.c_int),
              ('IsReversedForSpecialFunction',ct.c_bool)]
class MPSizectorS_HWTriggerSettingStructType(ct.Structure):
    _fields_=[('IsReversed',ct.c_bool),
              ('DelayIn100us',ct.c_uint16)]
class MPSizectorS_IOSettingsStructType(ct.Structure):
    _fields_=[('EXTIOOutput',ct.c_ubyte),
              ('EXTIOO0Setting',MPSizectorS_OutputPinSettingStructType),
              ('EXTIOO1Setting',MPSizectorS_OutputPinSettingStructType),
              ('HWTriggerSeting',MPSizectorS_HWTriggerSettingStructType)]
class MPSizectorS_SettingsStruct(ct.Structure):
    _fields_=[('BasicSetings',MPSizectorS_BasicSettingsStructType),
              ('ExposureSettings',MPSizectorS_ExposureSettingsStructType),
              ('ExternalExposureSettings',MPSizectorS_ExternalExposureSettingsStructType),
              ('ReconstructionSettings',MPSizectorS_ReconstructionSettingsStructType),
              ('MultiHeadSettings',MPSizectorS_MultiHeadSettingsStructType),
              ('PostProcessSettings',MPSizectorS_PostProcessSettingsStructType),
              ('IOSettings',MPSizectorS_IOSettingsStructType),
              ('GeneralSettings',MPSizectorS_GeneralSettingsStructType)]

class MPSizectorS_ExpROIRegionStructType(ct.Structure):
    _fields_=[
        ('ExpROIXCenter',ct.c_uint16),
        ('ExpROIYCenter',ct.c_uint16),
        ('ExpROIWidth',ct.c_uint16),
        ('ExpROIHeight',ct.c_uint16),
        ('ShapeType',ct.c_int),
        ('IsBase',ct.c_bool),
        ('Polarity',ct.c_int)
    ]
class MPSizectorS_SuppressExpParamsEnableStructType(ct.Structure):
    _fields_=[
        ('SuppressExpParam1Enable',ct.c_bool),
        ('SuppressExpParam2Enable',ct.c_bool),
        ('SuppressExpParam3Enable',ct.c_bool)
    ]
class MPSizectorS_FlipEnableStructType(ct.Structure):
    _fields_=[
        ('FlipXEnable',ct.c_bool),
        ('FlipYEnable',ct.c_bool)
    ]
class MPSizectorS_MonitorPositionStructType(ct.Structure):
    _fields_=[
        ('MonitorPositionX',ct.c_uint16),
        ('MonitorPositionY',ct.c_uint16)
    ]
class MPSizectorS_MonitorZStructType(ct.Structure):
    _fields_=[
        ('Z0',ct.c_float),
        ('Z1',ct.c_float),
        ('Z2',ct.c_float),
        ('Z3',ct.c_float)
    ]
class MPSizectorS_ExpertSettingsStructType(ct.Structure):
    _fields_=[
        ('ExpROINum',ct.c_ubyte),
        ('ExpROIRegion',MPSizectorS_ExpROIRegionStructType*4),
        ('LEDPWM',ct.c_ubyte),
        ('SuppressExpParamsEnable',MPSizectorS_SuppressExpParamsEnableStructType),
        ('FlipEnableStructType',MPSizectorS_FlipEnableStructType),
        ('AntiLampFlickerMode',ct.c_int),
        ('MonitorPosition',MPSizectorS_MonitorPositionStructType*4),
        ('MonitorZArr',MPSizectorS_MonitorZStructType*4)
    ]    
class MPSizectorS_HeadPackStructType(ct.Structure):
    _fields_=[("DeviceInfo",MPSizectorS_DeviceInfoStructType),
                 ("DataInfo",MPSizectorS_HeadPackDataInfoStructType),
                 ("BasicSettting",MPSizectorS_BasicSettingsStructType),
                 ("ExposureSetting",MPSizectorS_ExposureSettingsStructType),
                 ("ExternalExposureSetting",MPSizectorS_ExternalExposureSettingsStructType),
                 ("AutoHDRResult",MPSizectorS_AutoHDRResultStructType),
                 ("ReconstructionSetting",MPSizectorS_ReconstructionSettingsStructType),
                 ("MultiHeadSettings",MPSizectorS_MultiHeadSettingsStructType),
                 ("PostProcessSettings",MPSizectorS_PostProcessSettingsStructType),
                 ("GeneralSettings",MPSizectorS_GeneralSettingsStructType),
                 ("DebugInfo",MPSizectorS_HeadDebugInfoStructType),
                 ('ExpertSettings',MPSizectorS_ExpertSettingsStructType),
                 ('Reverse',ct.c_ubyte*96),
                 ('SettingsVersion',ct.c_float)]    
    DeviceInfo: MPSizectorS_DeviceInfoStructType
    DataInfo: MPSizectorS_HeadPackDataInfoStructType
    BasicSetting: MPSizectorS_BasicSettingsStructType
    ExposureSetting: MPSizectorS_ExposureSettingsStructType
    ExternalExposureSetting: MPSizectorS_ExternalExposureSettingsStructType
    AutoHDRResult: MPSizectorS_AutoHDRResultStructType
    ReconstructionSetting: MPSizectorS_ReconstructionSettingsStructType
    MultiHeadSettings: MPSizectorS_MultiHeadSettingsStructType
    PostProcessSettings: MPSizectorS_PostProcessSettingsStructType
    GeneralSettings: MPSizectorS_GeneralSettingsStructType
    DebugInfo: MPSizectorS_HeadDebugInfoStructType
    ExpertSettings: MPSizectorS_ExpertSettingsStructType
    Reverse: List[ct.c_ubyte]
    SettingsVersion: ct.c_float       
class MPSizectorS_DataFrameFloat3DStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(MPSizectorS_DataPointFloat3DStruct)),
              ("AuxiliaryWhite",ct.POINTER(ct.c_ubyte)),
              ("AuxiliaryRGB",ct.POINTER(ct.c_ubyte))]
    FrameInfo: MPSizectorS_HeadPackStructType
    Data: List[MPSizectorS_DataPointFloat3DStruct]
    AuxiliaryWhite: List[ct.c_ubyte]
    AuxiliaryRGB: List[ct.c_ubyte]
class MPSizectorS_DataFrameFix3DStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(MPSizectorS_DataPointFix3DStruct)),
              ("AuxiliaryWhite",ct.POINTER(ct.c_ubyte)),
              ("AuxiliaryRGB",ct.POINTER(ct.c_ubyte))]
class MPSizectorS_DataPointFixZMapStruct(ct.Structure):
    _fields_=[("Gray",ct.c_ubyte),
              ("Mask",ct.c_ubyte),
              ("Z",ct.c_ushort)]
class MPSizectorS_DataFrameFixZMapStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(MPSizectorS_DataPointFixZMapStruct)),
              ("AuxiliaryWhite",ct.POINTER(ct.c_ubyte)),
              ("AuxiliaryRGB",ct.POINTER(ct.c_ubyte))]
class MPSizectorS_DataFrameFixZMapSimpleStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(ct.c_ushort)),
              ("AuxiliaryWhite",ct.c_ubyte),
              ("AuxiliaryRGB",ct.POINTER(ct.c_ubyte))]
class MPSizectorS_DataFrame2DStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(ct.c_ubyte))]
class MPSizectorS_DataFrameUndefinedStruct(ct.Structure):
    _fields_=[("FrameInfo",MPSizectorS_HeadPackStructType),
              ("Data",ct.POINTER(ct.c_ubyte))]
#endregion
#region Method
def GetApiVersion():
    Mpsapi.GetAPIVersion.argtypes=None
    Mpsapi.GetAPIVersion.restype=ct.c_float
    return round(Mpsapi.GetAPIVersion(),3)
if MPSIZECTORS_API_VER!=GetApiVersion():
    print('API不一致,c++ api: '+str(GetApiVersion())+'Python Api: '+str(MPSIZECTORS_API_VER))
else:
    print('API对比通过')
def ConvertUnmanaData(mpf3dpc:MPSizectorS_DataFrameFloat3DStruct):
    undata=MPSizectorS_DataFrameUndefinedStruct()
    undata.FrameInfo=mpf3dpc.FrameInfo
    undata.Data=ct.cast(mpf3dpc.Data,ct.POINTER(ct.c_ubyte))
    return undata
def CreateSensor(logtype=ct.c_int,buffsize=ct.c_int):  
    Mpsapi.MPSizectorS_Create.argtypes=[ct.c_int,ct.c_int]
    Mpsapi.MPSizectorS_Create.restype=ct.POINTER(ct.c_ubyte)
    sensor=Mpsapi.MPSizectorS_Create(ct.c_int(logtype),ct.c_int(buffsize))
    return sensor
def SensorSetWorkMode(sensor,workmode):
    Mpsapi.MPSizectorS_SetWorkingMode.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_int]
    Mpsapi.MPSizectorS_SetWorkingMode.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetWorkingMode(sensor,workmode)
def SensorSetBinningState(sensor,binningstate):
    Mpsapi.MPSizectorS_SetBinningState.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_bool]
    Mpsapi.MPSizectorS_SetBinningState.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetBinningState(sensor,binningstate)
def SensorSetRoiX0Ration(sensor,x0):
    Mpsapi.MPSizectorS_SetROIX0Ratio.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetROIX0Ratio.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetROIX0Ratio(sensor,x0)
def SensorSetRoiY0Ration(sensor,y0):
    Mpsapi.MPSizectorS_SetROIY0Ratio.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetROIY0Ratio.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetROIY0Ratio(sensor,y0)
def SensorSetRoiWidthRation(sensor,width):
    Mpsapi.MPSizectorS_SetROIWidthRatio.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetROIWidthRatio.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetROIWidthRatio(sensor,width)
def SensorSetRoiHeightRation(sensor,height):
    Mpsapi.MPSizectorS_SetROIHeightRatio.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetROIHeightRatio.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetROIHeightRatio(sensor,height)
def SensorSetTriggerMode(sensor,triggermode):
    Mpsapi.MPSizectorS_SetTriggerSource.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_int]
    Mpsapi.MPSizectorS_SetTriggerSource.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetTriggerSource(sensor,triggermode)
def SensorSetExposurenumber(sensor,exposurenumber):
    exposuresettings=MPSizectorS_ExposureBasicSettingStructType(0,exposurenumber,0,0)
    Mpsapi.MPSizectorS_SetExposureBasicSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_ExposureBasicSettingStructType]
    Mpsapi.MPSizectorS_SetExposureBasicSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetExposureBasicSetting(sensor,exposuresettings)
def SensorSet3DIntensity1(sensor,intensity):
    Mpsapi.MPSizectorS_SetExposureIntensity3D_1st.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_float]
    Mpsapi.MPSizectorS_SetExposureIntensity3D_1st.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetExposureIntensity3D_1st(sensor,intensity)
def SensorSet3DIntensity2(sensor,intensity):
    Mpsapi.MPSizectorS_SetExposureIntensity3D_2nd.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_float]
    Mpsapi.MPSizectorS_SetExposureIntensity3D_2nd.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetExposureIntensity3D_2nd(sensor,intensity)
def SensorSet2DIntensity(sensor,intensity):
    Mpsapi.MPSizectorS_SetExposureIntensity2D.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_float]
    Mpsapi.MPSizectorS_SetExposureIntensity2D.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetExposureIntensity2D(sensor,intensity)
def SensorSetUsergain(sensor,gain):
    Mpsapi.MPSizectorS_SetUserGain.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetUserGain.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetUserGain(sensor,gain)
def SensorSetOverExposureFilterThr(sensor,thr):
    Mpsapi.MPSizectorS_SetOverExposureFilterThreshold.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetOverExposureFilterThreshold.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetOverExposureFilterThreshold(sensor,thr)
def SensorSetValidPointThreshold0(sensor,thr):
    Mpsapi.MPSizectorS_SetValidPointThreshold0.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetValidPointThreshold0.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetValidPointThreshold0(sensor,thr)
def SensorSetValidPointThreshold1(sensor,thr):
    Mpsapi.MPSizectorS_SetValidPointThreshold1.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetValidPointThreshold1.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetValidPointThreshold1(sensor,thr)
def SensorSetBurrFilterThreshold0(sensor,thr):
    Mpsapi.MPSizectorS_SetBurrFilterThreshold0.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetBurrFilterThreshold0.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetBurrFilterThreshold0(sensor,thr)
def SensorSetBurrFilterThreshold1(sensor,thr):
    Mpsapi.MPSizectorS_SetBurrFilterThreshold1.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetBurrFilterThreshold1.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetBurrFilterThreshold1(sensor,thr)
def SensorSetPreProcessLoopNum(sensor,loopnum):
    Mpsapi.MPSizectorS_SetPreProcessLoopNum.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetPreProcessLoopNum.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetPreProcessLoopNum(sensor,loopnum)
def SensorSetPreProcessThreshold(sensor,thr):
    Mpsapi.MPSizectorS_SetPreProcessThreshold.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_ubyte]
    Mpsapi.MPSizectorS_SetPreProcessThreshold.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetPreProcessThreshold(sensor,thr)
def SensorSetDataOutMode(sensor,dataoutmode):
    Mpsapi.MPSizectorS_SetDataOutMode.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_int]
    Mpsapi.MPSizectorS_SetDataOutMode.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetDataOutMode(sensor,dataoutmode)
def SensorGetSettings(sensor):
    Mpsapi.MPSizectorS_GetSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_SettingsStruct)]
    Mpsapi.MPSizectorS_GetSettings.restype=None
    settings_handle=ct.pointer(MPSizectorS_SettingsStruct())
    Mpsapi.MPSizectorS_GetSettings(sensor,settings_handle)
    return settings_handle[0]
def SensorSetHeadPackCallBack(sensor,mphpcb):
    Mpsapi.MPSizectorS_SetHeadPackCallBack(sensor,mphpcb)
def SensorSetDataCallBack(sensor,mpsdatacb):
    Mpsapi.MPSizectorS_SetDataCallBack(sensor,mpsdatacb)
def SensorSetStateCallBack(sensor,mpsstatecb):
    Mpsapi.MPSizectorS_SetDeviceStateChangeCallBack(sensor,mpsstatecb)
def SensorSetLogCallBack(sensor,mplogcb):
    Mpsapi.MPSizectorS_SetLogCallBack(sensor,mplogcb)
def SensorUpdateDeviceList(sensor):
    Mpsapi.MPSizectorS_UpdateDeviceList.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_UpdateDeviceList.restype=ct.c_bool
    return Mpsapi.MPSizectorS_UpdateDeviceList(sensor)
def SensorGetDeviceCount(sensor):
    Mpsapi.MPSizectorS_GetDeviceCount.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_GetDeviceCount.restype=ct.c_int
    return Mpsapi.MPSizectorS_GetDeviceCount(sensor)
def SensorGetDeviceInfo(sensor,index=type(ct.c_int())):
    Mpsapi.MPSizectorS_GetDeviceInfo.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_DeviceInfoStructType),ct.c_int]
    Mpsapi.MPSizectorS_GetDeviceInfo.restype=None
    DeviceInfo=ct.pointer(MPSizectorS_DeviceInfoStructType())
    Mpsapi.MPSizectorS_GetDeviceInfo(sensor,DeviceInfo,index)
    return DeviceInfo[0]
def SensorGetCurrentDeviceInfo(sensor):
    Mpsapi.MPSizectorS_GetCurrentDeviceInfo.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_DeviceInfoStructType)]
    Mpsapi.MPSizectorS_GetCurrentDeviceInfo.restype=None
    DeviceInfo=ct.pointer(MPSizectorS_DeviceInfoStructType())
    Mpsapi.MPSizectorS_GetCurrentDeviceInfo(sensor,DeviceInfo)
    return DeviceInfo[0]
def SensorGetBasicSettings(sensor):
    Mpsapi.MPSizectorS_GetBasicSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_BasicSettingsStructType)]
    Mpsapi.MPSizectorS_GetBasicSettings.restype=None
    BasiceSettingInfo_handle=ct.pointer(MPSizectorS_BasicSettingsStructType())
    Mpsapi.MPSizectorS_GetBasicSettings(sensor,BasiceSettingInfo_handle)
    return BasiceSettingInfo_handle[0]
def SensorGetExposureBasicSetting(sensor):
    Mpsapi.MPSizectorS_GetExposureBasicSetting.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_ExposureBasicSettingStructType)]
    Mpsapi.MPSizectorS_GetExposureBasicSetting.restype=None
    BasiceEpSettingInfo_handle=ct.pointer(MPSizectorS_ExposureBasicSettingStructType())
    Mpsapi.MPSizectorS_GetExposureBasicSetting(sensor,BasiceEpSettingInfo_handle)
    return BasiceEpSettingInfo_handle[0]
def SensorGetExposureSetting(sensor):
    Mpsapi.MPSizectorS_GetExposureSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_ExposureSettingsStructType)]
    Mpsapi.MPSizectorS_GetExposureSettings.restype=None
    ExpSettingInfo_handle=ct.pointer(MPSizectorS_ExposureSettingsStructType())
    Mpsapi.MPSizectorS_GetExposureSettings(sensor,ExpSettingInfo_handle)
    return ExpSettingInfo_handle[0]
def SensorGetReconstructionSettings(sensor):
    Mpsapi.MPSizectorS_GetReconstructionSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_ReconstructionSettingsStructType)]
    Mpsapi.MPSizectorS_GetReconstructionSettings.restype=None
    ReconstructSettingInfo_handle=ct.pointer(MPSizectorS_ReconstructionSettingsStructType())
    Mpsapi.MPSizectorS_GetReconstructionSettings(sensor,ReconstructSettingInfo_handle)
    return ReconstructSettingInfo_handle[0]
def SensorGetPostProcessSettings(sensor):
    Mpsapi.MPSizectorS_GetPostProcessSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_PostProcessSettingsStructType)]
    Mpsapi.MPSizectorS_GetPostProcessSettings.restype=None
    MPSizectorS_PostProcessSettings_handle=ct.pointer(MPSizectorS_PostProcessSettingsStructType())
    Mpsapi.MPSizectorS_GetPostProcessSettings(sensor,MPSizectorS_PostProcessSettings_handle)
    return MPSizectorS_PostProcessSettings_handle[0]
def SensorSetAutoReconnect(sensor,AutoConnectEnable):
    Mpsapi.MPSizectorS_SetAutoReconnect.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_bool]
    Mpsapi.MPSizectorS_SetAutoReconnect.restype=None
    Mpsapi.MPSizectorS_SetAutoReconnect(sensor,ct.c_bool(AutoConnectEnable))
def SensorGetDeviceState(sensor):
    Mpsapi.MPSizectorS_GetDeviceState.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_GetDeviceState.restype=ct.c_int
    return Mpsapi.MPSizectorS_GetDeviceState(sensor)
def SensorOpen(sensor,sensorinfo=MPSizectorS_DeviceInfoStructType):
    Mpsapi.MPSizectorS_Open.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_DeviceInfoStructType]
    Mpsapi.MPSizectorS_Open.restype=ct.c_bool
    return Mpsapi.MPSizectorS_Open(sensor,sensorinfo)
def SensorReconnect(sensor):
    Mpsapi.MPSizectorS_Reconnect.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_Reconnect.restype=ct.c_bool
    return Mpsapi.MPSizectorS_Reconnect(sensor)
def SensorClose(sensor):
    Mpsapi.MPSizectorS_Close.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_Close.restype=None
    Mpsapi.MPSizectorS_Close(sensor)
def SensorPhyReconnect(sensor):
    Mpsapi.MPSizectorS_PhyReconnect.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_PhyReconnect.restype=ct.c_bool
    return Mpsapi.MPSizectorS_PhyReconnect(sensor)
def SensorSetHoldState(sensor,holdstate=ct.c_bool):
    Mpsapi.MPSizectorS_SetHoldState.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_bool]
    Mpsapi.MPSizectorS_SetHoldState.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetHoldState(sensor,holdstate)
def SensorGetClibparam(sensor):
    Mpsapi.MPSizectorS_GetCalibParam.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(ct.c_float),ct.c_int]
    Mpsapi.MPSizectorS_GetCalibParam.restype=ct.c_bool
    Clibparamlist=[]
    for i in range(37):
        p=ct.c_float(0)
        Mpsapi.MPSizectorS_GetCalibParam(sensor,ct.pointer(p),ct.c_int(i))
        Clibparamlist.append(p.value)
    return Clibparamlist
def SensorSetUserRtMatrixEnableState(sensor,ISEnable):
    Mpsapi.MPSizectorS_SetUserRTMatrixEnableState.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_bool]
    Mpsapi.MPSizectorS_SetUserRTMatrixEnableState.res=ct.c_bool
    return Mpsapi.MPSizectorS_SetUserRTMatrixEnableState(sensor,ISEnable)
def SensorSetRangeCheckEnableState(sensor,ISEnable):
    Mpsapi.MPSizectorS_SetRangeCheckEnableState.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_bool]
    Mpsapi.MPSizectorS_SetRangeCheckEnableState.res=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckEnableState(sensor,ISEnable)
def SensorGetRangeCheck(sensor):
    Mpsapi.MPSizectorS_GetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_RangeCheckSettingStructType)]
    Mpsapi.MPSizectorS_GetRangeCheckSetting.restype=ct.c_bool
    rangestruct=MPSizectorS_RangeCheckSettingStructType()
    Mpsapi.MPSizectorS_GetRangeCheckSetting(sensor,ct.pointer(rangestruct))
    return rangestruct
def SensorSetRangeCheck_xmin(sensor,xmin):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(ranges.UXMax,xmin,ranges.UYMax,ranges.UYMin,ranges.UZMax,ranges.UZMin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)
def SensorSetRangeCheck_xmax(sensor,xmax):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(xmax,ranges.UXMin,ranges.UYMax,ranges.UYMin,ranges.UZMax,ranges.UZMin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)
def SensorSetRangeCheck_ymin(sensor,ymin):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(ranges.UXMax,ranges.UXMin,ranges.UYMax,ymin,ranges.UZMax,ranges.UZMin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)
def SensorSetRangeCheck_ymax(sensor,ymax):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(ranges.UXMax,ranges.UXMin,ymax,ranges.UYMin,ranges.UZMax,ranges.UZMin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)
def SensorSetRangeCheck_zmin(sensor,zmin):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(ranges.UXMax,ranges.UXMin,ranges.UYMax,ranges.UYMin,ranges.UZMax,zmin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)
def SensorSetRangeCheck_zmax(sensor,zmax):
    ranges=SensorGetRangeCheck(sensor)
    aranges= MPSizectorS_RangeCheckSettingStructType(ranges.UXMax,ranges.UXMin,ranges.UYMax,ranges.UYMin,zmax,ranges.UZMin)
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,aranges)    
def SensorSetRangeCheck(sensor,range):
    Mpsapi.MPSizectorS_SetRangeCheckSetting.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_RangeCheckSettingStructType]
    Mpsapi.MPSizectorS_SetRangeCheckSetting.restype=ct.c_bool
    Mpsapi.MPSizectorS_SetRangeCheckSetting(sensor,range)          
def SensorGetPostProcessSetting(sensor):
    Mpsapi.MPSizectorS_GetPostProcessSettings.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_PostProcessSettingsStructType)]
    Mpsapi.MPSizectorS_GetPostProcessSettings.restype=ct.c_bool
    postprocessetting=MPSizectorS_PostProcessSettingsStructType()
    Mpsapi.MPSizectorS_GetPostProcessSettings(sensor,ct.pointer(postprocessetting))
    return postprocessetting
def SensorSetPostProcessSetting(sensor,postprocessetting=MPSizectorS_PostProcessSettingsStructType):
    Mpsapi.MPSizectorS_SetPostProcessSettings.argtypes=[ct.POINTER(ct.c_ubyte),MPSizectorS_PostProcessSettingsStructType]
    Mpsapi.MPSizectorS_SetPostProcessSettings.restype=ct.c_bool
    return Mpsapi.MPSizectorS_SetPostProcessSettings(sensor,postprocessetting)
def SensorGetPhyFWVersion(sensor):
    Mpsapi.MPSizectorS_GetPhyFWVersion.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(ct.c_float)]
    Mpsapi.MPSizectorS_GetPhyFWVersion.restype=ct.c_bool
    phyfwversion=ct.pointer(ct.c_float())
    Mpsapi.MPSizectorS_GetPhyFWVersion(sensor,phyfwversion)
    return phyfwversion[0]
def SensorGetPhyInstanceID(sensor):
    Mpsapi.MPSizectorS_GetPhyInstanceID.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(ct.c_uint)]
    Mpsapi.MPSizectorS_GetPhyInstanceID.restype=ct.c_bool
    phyInstanceID=ct.pointer(ct.c_uint)
    Mpsapi.MPSizectorS_GetPhyInstanceID(sensor,phyInstanceID)
    return phyInstanceID[0]
#软件触发
def SensorSoftTrigger(sensor):
    Mpsapi.MPSizectorS_FireSoftwareTrigger.argtypes=[ct.POINTER(ct.c_ubyte)]
    Mpsapi.MPSizectorS_FireSoftwareTrigger.restype=ct.c_bool
    return Mpsapi.MPSizectorS_FireSoftwareTrigger(sensor)
# def SensorGetClibparam(sensor):
#     Mpsapi.MPSizectorS_GetCalibParamStruct.argtypes=[ct.POINTER(ct.c_ubyte),ct.POINTER(MPSizectorS_CalibParamStructType)]
#     Mpsapi.MPSizectorS_GetCalibParamStruct.restype=ct.c_bool
#     clibp= MPSizectorS_CalibParamStructType()
#     Mpsapi.MPSizectorS_GetCalibParamStruct(sensor,ct.pointer(clibp))
#     return clibp
#endregion
#region UtilsMethod
#获取高度伪彩色图缓存
def Uitls_GetColorDepthMap(mpdat,ColorMax=ct.c_float,ColorMin=ct.c_float):
    Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap.argtypes=[ct.POINTER(MPSizectorS_DataFrameUndefinedStruct),ct.POINTER(ct.c_ubyte),ct.POINTER(ct.c_ubyte),ct.POINTER(ct.c_ubyte),ct.c_float,ct.c_float]
    Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap.restype=None
    rbuffer=ct.POINTER(ct.c_ubyte)
    gbuffer=ct.POINTER(ct.c_ubyte)
    bbuffer=ct.POINTER(ct.c_ubyte)
    Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap(ct.pointer(mpdat),rbuffer,gbuffer,bbuffer,ColorMax,ColorMin)
    return [rbuffer,gbuffer,bbuffer]
#读取数据
def Uitls_LoadLoaclMpdata(fpath):   
    MpsApiLoadData=Mpsapi.MPSizectorS_Utils_Load
    MpsApiLoadData.restype=ct.c_bool
    MpsApiLoadData.argtypes=[ct.POINTER(MPSizectorS_DataFrameUndefinedStruct),ct.c_char_p,ct.POINTER(ct.c_float),ct.POINTER(ct.c_float)]
    data=ct.pointer(MPSizectorS_DataFrameUndefinedStruct())
    m=ct.c_float(10)
    n=ct.c_float(-10)
    res=MpsApiLoadData(data,ct.c_char_p(fpath), m, n)
    colorrange= MPSizectorS_ColorDepthRangeStruct()
    if res==True:
        colorrange.Max=m
        colorrange.Min=n
        return data[0],colorrange
#保存数据
def Utils_SaveLocalMpdat(udmpdat,fpath,colormaxf,colorminf):
    MpsApiSaveUdMpdat=Mpsapi.MPSizectorS_Utils_Save
    MpsApiSaveUdMpdat.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_char_p,ct.c_float,ct.c_float]
    MpsApiSaveUdMpdat.restype=ct.c_bool
    return MpsApiSaveUdMpdat(udmpdat,fpath,colormaxf,colorminf)
def Utils_FreeUnmanagerDataFrame(udmpdat):
    FreeDat=Mpsapi.MPSizectorS_Utils_FreeUnmanagedData
    FreeDat.argtypes=[MPSizectorS_DataFrameUndefinedStruct]
    FreeDat.restype=None
    FreeDat(udmpdat)
def Utils_SaveTiff(udmpdat,fpath,isconvert2rangeimage,isfloat):
    """保存数据为Tiff

    Args:
        udmpdat (_type_): 数据
        fpath (_type_): 文件路径
        isconvert2rangeimage (bool): 是否转为网格
        isfloat (bool): 是否转为浮点数（定点数）

    Returns:
        _type_: 执行成功/失败
    """
    MpsApiSaveUdMpdat=Mpsapi.MPSizectorS_Utils_SaveTIFF
    MpsApiSaveUdMpdat.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_bool,ct.c_char_p,ct.c_bool]
    MpsApiSaveUdMpdat.restype=ct.c_bool
    return MpsApiSaveUdMpdat(udmpdat,isconvert2rangeimage,fpath,isfloat)
def Utils_SavePly(udmpdat,fpath):
    """保存数据为Ply

    Args:
        udmpdat (mps.mpdat): 数据
        fpath (c_char_p): 文件路径

    Returns:
        _type_: 是否执行成功
    """
    MpsApiSaveUdMpdat=Mpsapi.MPSizectorS_Utils_SavePLY
    MpsApiSaveUdMpdat.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_char_p]
    MpsApiSaveUdMpdat.restype=ct.c_bool
    return MpsApiSaveUdMpdat(udmpdat,fpath)
def Utils_SavePcd(udmpdat,fpath):
    """保存数据为Pcd

    Args:
        udmpdat (mps.mpdat): 数据
        fpath (c_char_p): 文件路径

    Returns:
        _type_: 是否执行成功
    """
    MpsApiSaveUdMpdat=Mpsapi.MPSizectorS_Utils_SavePCD
    MpsApiSaveUdMpdat.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_char_p]
    MpsApiSaveUdMpdat.restype=ct.c_bool
    return MpsApiSaveUdMpdat(udmpdat,fpath)
def Uitls_ConvertTFloat3DDataFrame(mpdat)->MPSizectorS_DataFrameFloat3DStruct:
    """_summary_

    Args:
        mpdat (_type_): 盛相原始数据

    Returns:
        MPSizectorS_DataFrameFloat3DStruct: 浮点点云盛相
    """
    MpsApiConverTFloat3DDataFrame=Mpsapi.MPSizectorS_Utils_ConvertToFloat3DFrame
    MpsApiConverTFloat3DDataFrame.restype=MPSizectorS_DataFrameFloat3DStruct
    MpsApiConverTFloat3DDataFrame.argtypes=[MPSizectorS_DataFrameUndefinedStruct]
    return MpsApiConverTFloat3DDataFrame(mpdat)
def Uitls_ConvertTFix3DDataFrame(mpdat):
    MpsapiConverTFix3DDataFrame=Mpsapi.MPSizectorS_Utils_ConvertToFix3DFrame
    MpsapiConverTFix3DDataFrame.restype=MPSizectorS_DataFrameFix3DStruct
    MpsapiConverTFix3DDataFrame.argtypes=[MPSizectorS_DataFrameUndefinedStruct]
    return MpsapiConverTFix3DDataFrame(mpdat)
def Uitls_ConvertT2DDataFrame(mpdat):
    MpsapiConverT2DDataFrame=Mpsapi.MPSizectorS_Utils_ConvertTo2DFrame
    MpsapiConverT2DDataFrame.restype=MPSizectorS_DataFrame2DStruct
    MpsapiConverT2DDataFrame.argtypes=[MPSizectorS_DataFrameUndefinedStruct]
    return MpsapiConverT2DDataFrame(mpdat)
def Uitls_GetRoiMpdat(mpdat,x0,y0,w,h):
    if x0<0:
        x0=0
    if y0<0:
        y0=0
    roimpdat=MPSizectorS_DataFrameUndefinedStruct()
    Mpsapi.MPSizectorS_Utils_GetROIData.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.POINTER(MPSizectorS_DataFrameUndefinedStruct),ct.c_int,ct.c_int,ct.c_int,ct.c_int]
    Mpsapi.MPSizectorS_Utils_GetROIData.restype=None
    Mpsapi.MPSizectorS_Utils_GetROIData(mpdat,ct.pointer(roimpdat),x0,y0,w,h)
    fov_W = roimpdat.FrameInfo.DeviceInfo.XMax / 1.5 * 2.0
    fov_H = roimpdat.FrameInfo.DeviceInfo.YMax / 1.5 * 2.0
    X_accuracy = fov_W / roimpdat.FrameInfo.DeviceInfo.SensorWidht
    Y_accuracy = fov_H / roimpdat.FrameInfo.DeviceInfo.SensorHeight
    fov_W_Roi = w * X_accuracy
    fov_H_Roi = h * Y_accuracy
    roimpdat.FrameInfo.DeviceInfo.XMax = fov_W_Roi / 2 * 1.5
    roimpdat.FrameInfo.DeviceInfo.YMax = fov_H_Roi / 2 * 1.5
    return roimpdat
def Uitls_GetColorRange(mpdat):
    colorrange=MPSizectorS_ColorDepthRangeStruct()
    if mpdat.FrameInfo.DataInfo.DataFormat==0:
        fldat=Uitls_ConvertTFloat3DDataFrame(mpdat)
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Float3D.argtypes=[ct.POINTER(MPSizectorS_ColorDepthRangeStruct),MPSizectorS_HeadPackStructType,ct.POINTER(MPSizectorS_DataPointFloat3DStruct),ct.c_int,ct.c_float,ct.c_float]
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Float3D.restype=ct.c_bool
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Float3D(ct.pointer(colorrange),mpdat.FrameInfo,fldat.Data,ct.c_int(3),ct.c_float(0.002),ct.c_float(0.05))
    elif mpdat.FrameInfo.DataInfo.DataFormat==1:
        fxdat=Uitls_ConvertTFix3DDataFrame(mpdat)
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Fix3D.argtypes=[ct.POINTER(MPSizectorS_ColorDepthRangeStruct),MPSizectorS_HeadPackStructType,ct.POINTER(MPSizectorS_DataPointFix3DStruct),ct.c_int,ct.c_float,ct.c_float]
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Fix3D.restype=ct.c_bool
        Mpsapi.MPSizectorS_Utils_GetAutoColorDepthRange_Fix3D(ct.pointer(colorrange),mpdat.FrameInfo,fxdat.Data,ct.c_int(3),ct.c_float(0.002),ct.c_float(0.05))
    return colorrange 
def Uitls_GetDataPointInfo(mpdat,x,y):
    index=mpdat[0].FrameInfo.DataInfo.XPixResolution*y+x
    if mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.浮点数点云.value:
        datainfo=bytes(mpdat[0].Data[index*16:index*16+16])
        datapoint=MPSizectorS_DataPointFloat3DStruct(datainfo[0],datainfo[1],0,0,unpack('f', datainfo[4:8])[0],unpack('f',datainfo[8:12])[0],unpack('f',datainfo[12:16])[0])
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixPointCloud.value:
        datainfo=bytes(mpdat[0].Data[index*8:index*8+8])
        datapoint=MPSizectorS_DataPointFix3DStruct(datainfo[0],datainfo[1],unpack('H', datainfo[2:4])[0],unpack('H',datainfo[4:6])[0],unpack('H',datainfo[6:8])[0])
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixZMap.value:
        datainfo=bytes(mpdat[0].Data[index*4:index*4+4])
        datapoint=MPSizectorS_DataPointFixZMapStruct(datainfo[0],datainfo[1],unpack('H', datainfo[2:4])[0])
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixZMapSimple.value:
        datainfo=bytes(mpdat[0].Data[index*2:index*2+2])
        datapoint=(unpack('H', datainfo[0:2])[0])
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_Image2D.value:
        datainfo=bytes(mpdat[0].Data[index])
        datapoint=(datainfo[0])
        return  datapoint
def Uitls_GetDataPointStr(mpdat,x,y):
    index=mpdat[0].FrameInfo.DataInfo.XPixResolution*y+x
    if mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.浮点数点云.value:
        datainfo=bytes(mpdat[0].Data[index*16:index*16+16])
        datapoint=('Gray:'+str(datainfo[0])+'Mask:'+str(datainfo[1])+'X:'+str(round(unpack('f', datainfo[4:8])[0],3))+'Y:'+str(round(unpack('f',datainfo[8:12])[0],3))+'Z:'+str(round(unpack('f',datainfo[12:16])[0],3)))
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixPointCloud.value:
        datainfo=bytes(mpdat[0].Data[index*8:index*8+8])
        datapoint=('Gray:'+str(datainfo[0])+'Mask:'+str(datainfo[1])+'X'+str(unpack('H', datainfo[2:4])[0])+'Y:'+str(unpack('H',datainfo[4:6])[0])+'Z:'+str(unpack('H',datainfo[6:8])[0]))
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixZMap.value:
        datainfo=bytes(mpdat[0].Data[index*4:index*4+4])
        datapoint=('Gray:'+str(datainfo[0])+'Mask:'+str(datainfo[1])+'Z:'+str(unpack('H', datainfo[2:4])[0]))
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_FixZMapSimple.value:
        datainfo=bytes(mpdat[0].Data[index*2:index*2+2])
        datapoint=('Z:'+str(unpack('H', datainfo[0:2])[0]))
        return  datapoint
    elif mpdat[0].FrameInfo.DataInfo.DataFormat==MPSizectorS_DataFormatTypeEnum.MPSizectorS_DataFormatType_Image2D.value:
        datainfo=bytes(mpdat[0].Data[index])
        datapoint=('Gray:'+str(datainfo[0]))
        return  datapoint   
def Uitls_PostProcessRangeCheck_Delete(pointsarray,xmax=float("inf"),xmin=float("-inf"),ymax=float("inf"),ymin=float("-inf"),zmax=float("inf"),zmin=float("-inf") ):
    if zmin!=float("-inf") and zmax!=float("inf"):
        zmasks=np.where((pointsarray<zmin)|(pointsarray>zmax))
        new_pointsarray= np.delete(pointsarray,zmasks[0][(zmasks[1]==2)],0)
    if xmax!=float("inf") and xmin!=float("-inf"): 
        xmasks=np.where((new_pointsarray<xmin)|(new_pointsarray>xmax))
        new_pointsarray= np.delete(new_pointsarray,xmasks[0][(xmasks[1]==0)],0)
    if ymax!=float("inf") and ymin!=float("-inf"):
        ymasks=np.where((new_pointsarray<ymin)|(new_pointsarray>ymax))
        new_pointsarray= np.delete(new_pointsarray,ymasks[0][(ymasks[1]==1)],0)
    return new_pointsarray
def Uitls_PostProcessRemoveBurrps(mpdat=MPSizectorS_DataFrameUndefinedStruct,paramWinSize=7,paramWinSize2=5,paramSlopeLevel=10,paramNeighborCloseLevel=20,paramNeighborNumLevel=50,paramEdgeSuppressLevel=50):
    Mpsapi.PostProcessRemoveBurrs.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_uint]
    Mpsapi.PostProcessRemoveBurrs(mpdat,paramWinSize,paramWinSize2,paramSlopeLevel,paramNeighborCloseLevel,paramNeighborNumLevel,paramEdgeSuppressLevel)
def Uitls_PostProcessFiltrate(mpdat=MPSizectorS_DataFrameUndefinedStruct,paramWinSize=7,paramNeighborCloseLevel=80,paramNeighborNumLevel=80,filtrateMendPointOnly=False):
    Mpsapi.PostProcessFiltrate.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_bool]
    Mpsapi.PostProcessFiltrate(mpdat,paramWinSize,paramNeighborCloseLevel,paramNeighborNumLevel,filtrateMendPointOnly)
def Uitls_PostProcessMend(mpdat=MPSizectorS_DataFrameUndefinedStruct,paramWinSize=5,method=0,paramWinSize2=3):
    Mpsapi.PostProcessMend.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.c_uint,ct.c_uint,ct.c_uint]
    Mpsapi.PostProcessMend(mpdat,paramWinSize,method,paramWinSize2)
def Uitls_GetColorDepthImage(mpdat:MPSizectorS_DataFrameUndefinedStruct,IsAutoColor=bool,colormax=10.0,colormin=-10.0):
    w=mpdat.FrameInfo.DataInfo.XPixResolution
    h=mpdat.FrameInfo.DataInfo.YPixResolution
    numsize=w*h
    rb=(ct.c_byte*numsize)()
    gb=(ct.c_byte*numsize)()
    bb=(ct.c_byte*numsize)()
    if IsAutoColor:
        colorrange= Uitls_GetColorRange(mpdat)
        Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap(ct.pointer(mpdat),ct.cast(rb,ct.POINTER(ct.c_ubyte)),ct.cast(gb,ct.POINTER(ct.c_ubyte)),ct.cast(bb,ct.POINTER(ct.c_ubyte)),ct.c_float(colorrange.Max),ct.c_float(colorrange.Min))      
    else:            
        Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap(ct.pointer(mpdat),ct.cast(rb,ct.POINTER(ct.c_ubyte)),ct.cast(gb,ct.POINTER(ct.c_ubyte)),ct.cast(bb,ct.POINTER(ct.c_ubyte)),ct.c_float(colormax),ct.c_float(colormin))
    imgr=np.frombuffer(rb,dtype=np.uint8)
    imgg=np.frombuffer(gb,dtype=np.uint8)
    imgb=np.frombuffer(bb,dtype=np.uint8)
    imgr.resize(h,w)
    imgg.resize(h,w)
    imgb.resize(h,w)
    return cv.merge([imgr,imgg,imgb])
def Uitls_GetColorDepthImageBuffer(mpdat,IsAutoColor=bool,colormax=10.0,colormin=-10.0):
    w=mpdat.FrameInfo.DataInfo.XPixResolution
    h=mpdat.FrameInfo.DataInfo.YPixResolution
    numsize=w*h
    rb=(ct.c_byte*numsize)()
    gb=(ct.c_byte*numsize)()
    bb=(ct.c_byte*numsize)()
    if IsAutoColor:
        colorrange= Uitls_GetColorRange(mpdat)     
        Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap(ct.pointer(mpdat),ct.cast(rb,ct.POINTER(ct.c_ubyte)),ct.cast(gb,ct.POINTER(ct.c_ubyte)),ct.cast(bb,ct.POINTER(ct.c_ubyte)),ct.c_float(colorrange.Max),ct.c_float(colorrange.Min))      
    else:            
        Mpsapi.MPSizectorS_Utils_GetColorDepthBitmap(ct.pointer(mpdat),ct.cast(rb,ct.POINTER(ct.c_ubyte)),ct.cast(gb,ct.POINTER(ct.c_ubyte)),ct.cast(bb,ct.POINTER(ct.c_ubyte)),ct.c_float(colormax),ct.c_float(colormin))
    imgr=np.frombuffer(rb,dtype=np.uint8)
    imgg=np.frombuffer(gb,dtype=np.uint8)
    imgb=np.frombuffer(bb,dtype=np.uint8)
    imgr.resize(h,w)
    imgg.resize(h,w)
    imgb.resize(h,w)
    return cv.merge([imgr,imgg,imgb]).reshape(w*h,3)
def Uitls_GetClibparam(sensor):
    np.set_printoptions(precision=None,suppress=True)
    params=SensorGetClibparam(sensor)
    CamreaScal=np.zeros((3,1),dtype=np.float32)
    CamreaScal[0,0]=params[4]
    CamreaScal[1,0]=params[5]
    CamreaScal[2,0]=1
    CameraMat=np.zeros((3,3),dtype=np.float32)
    CameraMat[0,0]=params[0]
    CameraMat[1,0]=0
    CameraMat[2,0]=0
    CameraMat[0,1]=0
    CameraMat[1,1]=params[1]
    CameraMat[2,1]=0
    CameraMat[0,2]=params[2]
    CameraMat[1,2]=params[3]
    CameraMat[2,2]=1
    CKappa=params[6]
    CameraExRtMat=np.zeros((4,3))
    CameraExRtMat[0,0]=params[7]
    CameraExRtMat[1,0]=params[8]
    CameraExRtMat[2,0]=params[9]
    CameraExRtMat[0,1]=params[10]
    CameraExRtMat[1,1]=params[11]
    CameraExRtMat[2,1]=params[12]
    CameraExRtMat[0,2]=params[13]
    CameraExRtMat[1,2]=params[14]
    CameraExRtMat[2,2]=params[15]
    CameraExRtMat[3,0]=params[16]
    CameraExRtMat[3,1]=params[17]
    CameraExRtMat[3,2]=params[18]
    return[CameraMat,CamreaScal,CKappa,CameraExRtMat]
def Uitls_SetExtRTMat(sensor):
        clibparam= Uitls_GetClibparam(sensor)   
        postprocesssetting=MPSizectorS_PostProcessSettingsStructType()
        Mpsapi.MPSizectorS_GetPostProcessSettings(sensor,ct.pointer(postprocesssetting))
        postprocesssetting.RTMatrix.R00=clibparam[3][0,0]
        postprocesssetting.RTMatrix.R01=clibparam[3][1,0]
        postprocesssetting.RTMatrix.R02=clibparam[3][2,0]
        postprocesssetting.RTMatrix.R10=clibparam[3][0,1]
        postprocesssetting.RTMatrix.R11=clibparam[3][1,1]
        postprocesssetting.RTMatrix.R12=clibparam[3][2,1]
        postprocesssetting.RTMatrix.R20=clibparam[3][0,2]
        postprocesssetting.RTMatrix.R21=clibparam[3][1,2]
        postprocesssetting.RTMatrix.R22=clibparam[3][2,2]
        postprocesssetting.RTMatrix.T0=clibparam[3][3,0]
        postprocesssetting.RTMatrix.T1=clibparam[3][3,1]
        postprocesssetting.RTMatrix.T2=clibparam[3][3,2]
        print(Mpsapi.MPSizectorS_SetPostProcessSettings(sensor,postprocesssetting))
        print(Mpsapi.MPSizectorS_SetUserRTMatrixEnableState(sensor,True))
def Utils_SetRTMat(sensor,rtmat):
    postprocesssetting=MPSizectorS_PostProcessSettingsStructType()
    Mpsapi.MPSizectorS_GetPostProcessSettings(sensor,ct.pointer(postprocesssetting))
    postprocesssetting.RTMatrix.R00=rtmat[0][0]
    postprocesssetting.RTMatrix.R01=rtmat[0][1]
    postprocesssetting.RTMatrix.R02=rtmat[0][2]
    postprocesssetting.RTMatrix.R10=rtmat[1][0]
    postprocesssetting.RTMatrix.R11=rtmat[1][1]
    postprocesssetting.RTMatrix.R12=rtmat[1][2]
    postprocesssetting.RTMatrix.R20=rtmat[2][0]
    postprocesssetting.RTMatrix.R21=rtmat[2][1]
    postprocesssetting.RTMatrix.R22=rtmat[2][2]
    postprocesssetting.RTMatrix.T0=rtmat[3][0]
    postprocesssetting.RTMatrix.T1=rtmat[3][1]
    postprocesssetting.RTMatrix.T2=rtmat[3][2]
    print(Mpsapi.MPSizectorS_SetPostProcessSettings(sensor,postprocesssetting))
    print(Mpsapi.MPSizectorS_SetUserRTMatrixEnableState(sensor,True))
def Uitls_Distorted(u,v,k):
    return 2*u/(1+ math.sqrt(1-4*k*(u*u+v*v)))
def Uitls_UnDistorted(u,v,k):
    return u/(1+k*(u*u+v*v))
def Uitls_FromCcordToPcord(cameramats,datapoint:MPSizectorS_DataPointFloat3DStruct):
    u=(datapoint.X)/(datapoint.Z)
    v=(datapoint.Y)/(datapoint.Z)      
    uv=np.asarray([u,v,1])
    uv.resize(3,1)
    u11=(cameramats[0][0,0]*u*cameramats[1][0,0])
    v11=(cameramats[0][1,1]*v*cameramats[1][1,0])
    u1= Uitls_Distorted(u11,v11,cameramats[2])
    v1= Uitls_Distorted(v11,u11,cameramats[2])
    x=u1/cameramats[1][0,0]+cameramats[0][0,2]
    y=v1/cameramats[1][1,0]+cameramats[0][1,2]
    return [x,y]
def Uitls_FromCcordToPcord(cameramats,datapoint:np.ndarray):
    u=(datapoint[0])/(datapoint[2])
    v=(datapoint[1])/(datapoint[2])      
    uv=np.asarray([u,v,1])
    uv.resize(3,1)
    u11=(cameramats[0][0,0]*u*cameramats[1][0,0])
    v11=(cameramats[0][1,1]*v*cameramats[1][1,0])
    u1= Uitls_Distorted(u11,v11,cameramats[2])
    v1= Uitls_Distorted(v11,u11,cameramats[2])
    x=u1/cameramats[1][0,0]+cameramats[0][0,2]
    y=v1/cameramats[1][1,0]+cameramats[0][1,2]
    return [x,y]
def Utils_DownSamplingData(mpdat:MPSizectorS_DataFrameUndefinedStruct,downtime:ct.c_int):
    Mpsapi.MPSizectorS_Utils_DownSamplingData.argtypes=[MPSizectorS_DataFrameUndefinedStruct,ct.POINTER(MPSizectorS_DataFrameUndefinedStruct),ct.c_int]
    Mpsapi.MPSizectorS_Utils_DownSamplingData.restype=None
    downsamplingdata=MPSizectorS_DataFrameUndefinedStruct()
    Mpsapi.MPSizectorS_Utils_DownSamplingData(mpdat,downsamplingdata,downtime)
    return downsamplingdata
def Np_MatPoints_Create_MpFpc(mpdat:MPSizectorS_DataFrameFloat3DStruct):
    w=mpdat.FrameInfo.DataInfo.XPixResolution
    h=mpdat.FrameInfo.DataInfo.YPixResolution
    pointsnum= w*h
    dt=np.dtype({'names':['G','M','R1','R2','X','Y','Z'], 'formats':['B','B','B','B','f4','f4','f4'], 'offsets':[0,1,2,3,4,8,12], 'titles':['Gv','Mv','Rv1','Rv2','Xv','Yv','Zv'], 'itemsize':16})
    barray = bytearray(pointsnum*16)
    ptr1 = (ct.c_ubyte * (pointsnum*16)).from_buffer(barray)
    ct.memmove(ptr1,mpdat.Data, pointsnum*16)
    matpoints =np.frombuffer(ptr1,dt,pointsnum)
    matpoints.resize(h,w)
    return np.lib.recfunctions.structured_to_unstructured(matpoints[['G','M','R1','R2','X','Y','Z']],dtype=np.float32)
def Np_MatPoints_Create_MpFpcdataptr(w,h,data_ptr):
    pointsnum= w*h
    dt=np.dtype({'names':['G','M','R1','R2','X','Y','Z'], 'formats':['B','B','B','B','f4','f4','f4'], 'offsets':[0,1,2,3,4,8,12], 'titles':['Gv','Mv','Rv1','Rv2','Xv','Yv','Zv'], 'itemsize':16})
    barray = bytearray(pointsnum*16)
    ptr1 = (ct.c_ubyte * (pointsnum*16)).from_buffer(barray)
    ct.memmove(ptr1,data_ptr, pointsnum*16)
    matpoints =np.frombuffer(ptr1,dt,pointsnum)
    matpoints.resize(h,w)
    return structured_to_unstructured(matpoints[['G','M','R1','R2','X','Y','Z']],dtype=np.float32)
#endregion
#region HighLevelCameara
class Mpscameramanager():
    manager=None
    EmployerList=[]
    EmployerNameList=[]
    def __init__(self) -> None:
        self.manager=CreateSensor(0,1)
    def Find_Employer(self):
        Mpscameramanager.EmployerNameList=[]
        SensorUpdateDeviceList(self.manager)
        mpsdevicenum= SensorGetDeviceCount(self.manager)#获取找到的设备数量
        for i in range(mpsdevicenum):
            self.EmployerList.append(SensorGetDeviceInfo(self.manager,i))
            self.EmployerNameList.append(self.EmployerList[i].DeviceNumber)
    @classmethod
    def KeepCheckingWork(self,worker,deline,state,checkinterval=0.05):
        """监控相机状态函数,为相机设置一个目标状态，如果相机在限定时间内，不能达到目标状态，则返回失败。
        Args:
            worker (_type_): 相机
            deline (_type_): 时间
            state (_type_): 目标状态
            checkinterval (_type_): 检查间隔,默认0.05
        Returns:
            _type_: 相机是否达到目标状态
        """
        tic= time.time()
        while (time.time()-tic)<deline and (not worker.state==state):
            time.sleep(checkinterval)
        if worker.state==state :
            return True
        else:
            print('Error:状态超时') 
            return False
class Mpscameraworker():
    def __init__(self,workerinfo) -> None: 
        self.lastwork=None
        self.state=-1
        self.name=workerinfo.DeviceNumber
        self.worker=CreateSensor(0,1)
        self.info=workerinfo
        print('打开相机{}'.format(self.Employed()))
        self.dc=self.dcc()
        self.lc=self.lcc()
        self.sc=self.scc()
    def Employed(self):
        return SensorOpen(self.worker,self.info)
    def Fired(self):
        SensorClose(self.worker)        
    def TakeImage(self):
        """采图,将相机状态置为未知
        """
        self.lastwork=None
        self.state=-1
        SensorSoftTrigger(self.worker)
        while self.state!=2:
            time.sleep(0.1)
    def dcc(self):
        @ct.CFUNCTYPE(None,ct.c_int,MPSizectorS_DataFrameUndefinedStruct)
        def dc(datatyppe,data):
            self.lastwork=data
            print('数据回调完成,数据格式:{}'.format(MPSizectorS_DataFormatTypeEnum(datatyppe).name))
        SensorSetDataCallBack(self.worker,dc)
        return dc
    def lcc(self):
        @ct.CFUNCTYPE(None,ct.c_char_p)
        def lc(loginfo):
            if not ('0200' in str(loginfo)):
                print('日志回调: '+str(loginfo))
        SensorSetLogCallBack(self.worker,lc)
        return lc
    def scc(self):
        @ct.CFUNCTYPE(None,ct.c_int)
        def sc(state):
            self.state=state
            print('状态回调:'+MPSizectorS_DeviceStateTypeEnum(state).name)
        SensorSetStateCallBack(self.worker,sc)
        return sc
class Mpscamera():
    def __init__(self) -> None:
        self.info={'name':'未知',
                   'snumber':'未知',
                   'activestate':'未知',
                   'hwvision':'未知',
                   'fwvision':'未知',
                   'icsize':'未知',
                   'interface':'未知'
        }
        self.basicsettings={'WorkingMode':'未知',
                            'HoldState':'未知',
                            'BinningState':'未知',
                            'RoiX0Rodio':'0',
                            'RoiY0Rodio':'0',
                            'RoiWidhtRodio':'0',
                            'RoiHeightRodio':'0',
                            'TriggerSource':'未知'
        }
        self.basicexpsettings={'ExposureMode':'未知',
                               'ExposureNum':'0',
                               'AutoHDRPriority':'未知',
                               'AutoPHDRQuility':'未知'                         
        }
        self.expsettings={'UserGain':'0',
                          'ExposureIntensity3D_1st':'0',
                          'ExposureIntensity3D_2st':'0',
                          'ExposureIntensity3D_3st':'0',
                          'ExposureIntensity2D':'0',
                          'MultiHeadExpoVarMode':'0',
                          'MultiHeadExpoVarRatio':'0'       
        }
        self.reconstructsettings={'OverExposureFilterThreshold':'0',
                                  'ValidPointThreshold0':'0',
                                  'ValidPointThreshold1':'0',
                                  'BurrFilterThreshold0':'0',
                                  'BurrFilterThreshold1':'0',
                                  'PreProcessLoopNum':'0',
                                  'PreProcessThreshold':'0'
        }
        self.postprocesssetting={'DataOutMode':'未知',
                                 'EnableREMatrix':'未知',
                                 'RtMatrix':'0',
                                 'PointScaleSetting':'0',
                                 'RangeCheckEnableState':'未知',
                                 'RangeCheckSetting':[0,0,0,0,0,0] 
        }
    def GetCameraInfoFromDevice(self,sensor_handle):
        currentdeviceinfo=SensorGetCurrentDeviceInfo(sensor_handle)
        currentbasicsettings=SensorGetBasicSettings(sensor_handle)
        currentexpbasicsettings=SensorGetExposureBasicSetting(sensor_handle)
        currentexpsettings=SensorGetExposureSetting(sensor_handle)
        currentreconsturctsettings=SensorGetReconstructionSettings(sensor_handle)
        currentpostprocesssettings=SensorGetPostProcessSettings(sensor_handle)
        self.info={'name':str(currentdeviceinfo.DeviceName),
                   'snumber':str(currentdeviceinfo.DeviceNumber),
                   'activestate':str(currentdeviceinfo.IsActive),
                   'hwvision':str(currentdeviceinfo.HWVersion),
                   'fwvision':str(currentdeviceinfo.FWVersion),
                   'icsize':(str(currentdeviceinfo.SensorWidht)+'*'+str(currentdeviceinfo.SensorHeight)),
                   'interface':MPSizectorS_InterfaceTypeEnum(currentdeviceinfo.InterfaceType).name
        }
        self.basicsettings={'WorkingMode':MPSizectorS_WorkingModeTypeEnum(currentbasicsettings.WorkingMode).name,
                            'HoldState':str(currentbasicsettings.HoldState),
                            'BinningState':str(currentbasicsettings.BinningState),
                            'RoiX0Rodio':str(currentbasicsettings.RoiX0Rodio),
                            'RoiY0Rodio':str(currentbasicsettings.RoiY0Rodio),
                            'RoiWidhtRodio':str(currentbasicsettings.RoiWidhtRodio),
                            'RoiHeightRodio':str(currentbasicsettings.RoiHeightRodio),
                            'TriggerSource':MPSizectorS_TriggerSourceTypeEnum(currentbasicsettings.TriggerSource).name
        }
        self.basicexpsettings={'ExposureMode':MPSizectorS_ExposureModeTypeEnum(currentexpbasicsettings.ExposureMode).name,
                               'ExposureNum':str(currentexpbasicsettings.ExposureNum),
                               'AutoHDRPriority':str(currentexpbasicsettings.AutoHDRPriority),
                               'AutoPHDRQuility':str(currentexpbasicsettings.AutoPHDRQuility)                          
        }
        self.expsettings={'UserGain':str(currentexpsettings.UserGain),
                          'ExposureIntensity3D_1st':str(currentexpsettings.ExposureIntensity3D_1st),
                          'ExposureIntensity3D_2st':str(currentexpsettings.ExposureIntensity3D_2st),
                          'ExposureIntensity3D_3st':str(currentexpsettings.ExposureIntensity3D_3st),
                          'ExposureIntensity2D':str(currentexpsettings.ExposureIntensity2D),
                          'MultiHeadExpoVarMode':str(currentexpsettings.MultiHeadExpoVarMode),
                          'MultiHeadExpoVarRatio':str(currentexpsettings.MultiHeadExpoVarRatio)        
        }
        self.reconstructsettings={'OverExposureFilterThreshold':str(currentreconsturctsettings.OverExposureFilterThreshold),
                                  'ValidPointThreshold0':str(currentreconsturctsettings.ValidPointThreshold0),
                                  'ValidPointThreshold1':str(currentreconsturctsettings.ValidPointThreshold1),
                                  'BurrFilterThreshold0':str(currentreconsturctsettings.BurrFilterThreshold0),
                                  'BurrFilterThreshold1':str(currentreconsturctsettings.BurrFilterThreshold1),
                                  'PreProcessLoopNum':str(currentreconsturctsettings.PreProcessLoopNum),
                                  'PreProcessThreshold':str(currentreconsturctsettings.PreProcessThreshold)
        }
        self.postprocesssetting={'DataOutMode':MPSizectorS_DataFormatTypeEnum(currentpostprocesssettings.DataOutMode).name,
                                 'EnableREMatrix':str(currentpostprocesssettings.UserRTMatrixEnableState),
                                 'RtMatrix':mpsrtmat2string(currentpostprocesssettings.RTMatrix),
                                 'PointScaleSetting':mpspointscale2str(currentpostprocesssettings.PointScaleSetting),
                                 'RangeCheckEnableState':str(currentpostprocesssettings.RangeCheckEnableState),
                                 'RangeCheckSetting':mpsrange2str(currentpostprocesssettings.RangeCheckSetting)            
        }
    def GetCameraInfoFromMpdat(self,mpdat_handle=ct.POINTER(MPSizectorS_DataFrameUndefinedStruct)):    
        currentdeviceinfo=mpdat_handle[0].FrameInfo.DeviceInfo
        currentbasicsettings=mpdat_handle[0].FrameInfo.BasicSettting
        currentexpsettings=mpdat_handle[0].FrameInfo.ExposureSetting
        currentexpbasicsettings=currentexpsettings.ExposureBasicSetting
        currentreconsturctsettings=mpdat_handle[0].FrameInfo.ReconstructionSetting
        currentpostprocesssettings=mpdat_handle[0].FrameInfo.PostProcessSettings
        self.info={'name':str(currentdeviceinfo.DeviceName),
                   'snumber':str(currentdeviceinfo.DeviceNumber),
                   'activestate':str(currentdeviceinfo.IsActive),
                   'hwvision':str(currentdeviceinfo.HWVersion),
                   'fwvision':str(currentdeviceinfo.FWVersion),
                   'icsize':(str(currentdeviceinfo.SensorWidht)+'*'+str(currentdeviceinfo.SensorHeight)),
                   'interface':MPSizectorS_InterfaceTypeEnum(currentdeviceinfo.InterfaceType).name
        }
        self.basicsettings={'WorkingMode':MPSizectorS_WorkingModeTypeEnum(currentbasicsettings.WorkingMode).name,
                            'HoldState':str(currentbasicsettings.HoldState),
                            'BinningState':str(currentbasicsettings.BinningState),
                            'RoiX0Rodio':str(currentbasicsettings.RoiX0Rodio),
                            'RoiY0Rodio':str(currentbasicsettings.RoiY0Rodio),
                            'RoiWidhtRodio':str(currentbasicsettings.RoiWidhtRodio),
                            'RoiHeightRodio':str(currentbasicsettings.RoiHeightRodio),
                            'TriggerSource':MPSizectorS_TriggerSourceTypeEnum(currentbasicsettings.TriggerSource).name
        }
        self.basicexpsettings={'ExposureMode':MPSizectorS_ExposureModeTypeEnum(currentexpbasicsettings.ExposureMode).name,
                               'ExposureNum':str(currentexpbasicsettings.ExposureNum),
                               'AutoHDRPriority':str(currentexpbasicsettings.AutoHDRPriority),
                               'AutoPHDRQuility':str(currentexpbasicsettings.AutoPHDRQuility)                          
        }
        self.expsettings={'UserGain':str(currentexpsettings.UserGain),
                          'ExposureIntensity3D_1st':str(currentexpsettings.ExposureIntensity3D_1st),
                          'ExposureIntensity3D_2st':str(currentexpsettings.ExposureIntensity3D_2st),
                          'ExposureIntensity3D_3st':str(currentexpsettings.ExposureIntensity3D_3st),
                          'ExposureIntensity2D':str(currentexpsettings.ExposureIntensity2D),
                          'MultiHeadExpoVarMode':str(currentexpsettings.MultiHeadExpoVarMode),
                          'MultiHeadExpoVarRatio':str(currentexpsettings.MultiHeadExpoVarRatio)        
        }
        self.reconstructsettings={'OverExposureFilterThreshold':str(currentreconsturctsettings.OverExposureFilterThreshold),
                                  'ValidPointThreshold0':str(currentreconsturctsettings.ValidPointThreshold0),
                                  'ValidPointThreshold1':str(currentreconsturctsettings.ValidPointThreshold1),
                                  'BurrFilterThreshold0':str(currentreconsturctsettings.BurrFilterThreshold0),
                                  'BurrFilterThreshold1':str(currentreconsturctsettings.BurrFilterThreshold1),
                                  'PreProcessLoopNum':str(currentreconsturctsettings.PreProcessLoopNum),
                                  'PreProcessThreshold':str(currentreconsturctsettings.PreProcessThreshold)
        }
        self.postprocesssetting={'DataOutMode':MPSizectorS_DataFormatTypeEnum(currentpostprocesssettings.DataOutMode),
                                 'EnableREMatrix':str(currentpostprocesssettings.UserRTMatrixEnableState),
                                 'RtMatrix':mpsrtmat2string(currentpostprocesssettings.RTMatrix),
                                 'PointScaleSetting':mpspointscale2str(currentpostprocesssettings.PointScaleSetting),
                                 'RangeCheckEnableState':str(currentpostprocesssettings.RangeCheckEnableState),
                                 'RangeCheckSetting':mpsrange2str(currentpostprocesssettings.RangeCheckSetting)            
        }
#endregion