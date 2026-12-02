using UnityEngine.Experimental.Rendering;
using UnityEngine.Experimental.Rendering.RenderGraphModule;

namespace UnityEngine.Rendering.HighDefinition
{
    class HDReflectionDenoiser
    {
        //ComputeShader m_ReflectionDenoiserCS;
        //Texture2D m_ReflectionFilterMapping;
        //int s_TemporalAccumulationFullResKernel;
        //int s_TemporalAccumulationHalfResKernel;
        //int s_CopyHistoryKernel;
        //int s_BilateralFilterH_FRKernel;
        //int s_BilateralFilterV_FRKernel;
        //int s_BilateralFilterH_HRKernel;
        //int s_BilateralFilterV_HRKernel;

        int m_ReflectionResolve_FRKernelGGX_UE;
        int m_TemporalAccumulationFullResKernelGGX_UE;
        int m_BilateralFilter_FRKernelGGX_UE;
        int m_CopyHistoryKernel_UE;
        int m_SuperSample_Kernel;
        //add
        // 添加新的Kernel索引
        int m_SpatioTemporalMaskKernel;
        //int m_ClearTimestampKernel;
        
        // 添加自定义的ProfilingSampler
        private static readonly ProfilingSampler m_SpatioTemporalMaskSampler = new ProfilingSampler("RaytracingSpatioTemporalMask");
        //private static readonly ProfilingSampler m_CopyHistorySampler = new ProfilingSampler("RaytracingCopyHistory");

        // 配置参数
        [System.Serializable]
        public class SpatioTemporalMaskConfig
        {
            public float albedoWeight = 0.4f;
            public float depthWeight = 0.3f;
            public float normalWeight = 0.3f;
            public float thresholdK = 1.2f;
            public float positionLimitSquared = 0.0016f;
            public float normalLimitSquared = 0.25f;
        }
        public SpatioTemporalMaskConfig maskConfig = new SpatioTemporalMaskConfig();
        // 性能测量数据
        /*private float m_AverageGPUTime = 0f;
        private int m_FrameCount = 0;
        private System.Diagnostics.Stopwatch m_CPUTimer = new System.Diagnostics.Stopwatch();*/

        ComputeShader m_ReflectionDenoiserCS_WXD;
        static TextureHandle m_HistoryColorTex = TextureHandle.nullHandle;
        static TextureHandle m_HistoryDepthTex = TextureHandle.nullHandle;
        static TextureHandle m_HistoryNumFramesAccumulatedTex = TextureHandle.nullHandle;
        static TextureHandle m_HistoryHelpTex = TextureHandle.nullHandle;
        // 添加历史帧缓冲区???
        private ComputeBuffer m_HistoryAlbedo;
        private ComputeBuffer m_HistoryNormal;
        //private ComputeBuffer m_TimestampBuffer;

        public HDReflectionDenoiser()
        {
        }

        public void Init(HDRenderPipelineRayTracingResources rpRTResources)
        {
            //m_ReflectionDenoiserCS = rpRTResources.reflectionDenoiserCS;
            //m_ReflectionFilterMapping = rpRTResources.reflectionFilterMapping;
            //
            //// Fetch all the kernels we shall be using
            //s_TemporalAccumulationFullResKernel = m_ReflectionDenoiserCS.FindKernel("TemporalAccumulationFullRes");
            //s_TemporalAccumulationHalfResKernel = m_ReflectionDenoiserCS.FindKernel("TemporalAccumulationHalfRes");
            //s_CopyHistoryKernel = m_ReflectionDenoiserCS.FindKernel("CopyHistory");
            //s_BilateralFilterH_FRKernel = m_ReflectionDenoiserCS.FindKernel("BilateralFilterH_FR");
            //s_BilateralFilterV_FRKernel = m_ReflectionDenoiserCS.FindKernel("BilateralFilterV_FR");
            //s_BilateralFilterH_HRKernel = m_ReflectionDenoiserCS.FindKernel("BilateralFilterH_HR");
            //s_BilateralFilterV_HRKernel = m_ReflectionDenoiserCS.FindKernel("BilateralFilterV_HR");

            m_ReflectionDenoiserCS_WXD = rpRTResources.reflectionDenoiserCS;

            if (m_ReflectionDenoiserCS_WXD != null)
            {
                m_ReflectionResolve_FRKernelGGX_UE = m_ReflectionDenoiserCS_WXD.FindKernel("ReflectionResolveFullRes_GGX_UE");
                m_TemporalAccumulationFullResKernelGGX_UE = m_ReflectionDenoiserCS_WXD.FindKernel("TemporalAccumulationFullRes_GGX_UE");
                m_CopyHistoryKernel_UE = m_ReflectionDenoiserCS_WXD.FindKernel("CopyHistory_UE");
                m_BilateralFilter_FRKernelGGX_UE = m_ReflectionDenoiserCS_WXD.FindKernel("BilateralFilter_FR_GGX_UE");
                m_SuperSample_Kernel = m_ReflectionDenoiserCS_WXD.FindKernel("SuperSample");
                m_SpatioTemporalMaskKernel = m_ReflectionDenoiserCS_WXD.FindKernel("ComputeSpatioTemporalMask");
                //m_ClearTimestampKernel = m_ReflectionDenoiserCS_WXD.FindKernel("ClearTimestampBuffer");
            }
            //add
            // 初始化历史帧缓冲区
            /*m_HistoryAlbedo = RTHandles.Alloc(
                Vector2.one, 
                colorFormat: GraphicsFormat.R16G16B16A16_SFloat, 
                dimension: TextureXR.dimension, 
                name: "HistoryAlbedo"
            );

            m_HistoryNormal = RTHandles.Alloc(
                Vector2.one, 
                colorFormat: GraphicsFormat.R16G16B16A16_SFloat, 
                dimension: TextureXR.dimension, 
                name: "HistoryNormal"
            );*/
            // 初始化时间戳缓冲区
            //m_TimestampBuffer = new ComputeBuffer(2, sizeof(uint) * 2, ComputeBufferType.Default);
        }

        public void Release()
        {
            /*m_HistoryAlbedo?.Release();
            m_HistoryNormal?.Release();*/
            //m_TimestampBuffer?.Release();
        }

        public static TextureHandle CreateRenderGraphTexture(RenderGraph renderGraph, GraphicsFormat graphicsFormat, string name, bool clear, int width, int height)
        {
            TextureDesc rgDesc = new TextureDesc(width, height);
            rgDesc.dimension = TextureDimension.Tex2D;
            rgDesc.clearBuffer = clear;
            rgDesc.bindTextureMS = false;
            rgDesc.colorFormat = graphicsFormat;
            rgDesc.depthBufferBits = (DepthBits)0;
            rgDesc.slices = 1;
            rgDesc.msaaSamples = MSAASamples.None;
            rgDesc.name = name;
            rgDesc.enableRandomWrite = true;
            rgDesc.isShadowMap = false;
            rgDesc.filterMode = FilterMode.Point;
            rgDesc.wrapMode = TextureWrapMode.Clamp;
            rgDesc.useMipMap = true;
            return renderGraph.CreateTexture(rgDesc);
        }

        public static TextureHandle GetRenderGraphSharedTexture(TextureHandle texture, RenderGraph renderGraph, GraphicsFormat graphicsFormat, string name, int width, int height)
        {
            if (texture.Equals(TextureHandle.nullHandle) || !texture.IsValid())
            {
                TextureDesc rgDesc = new TextureDesc(width, height);
                rgDesc.dimension = TextureDimension.Tex2D;
                rgDesc.clearBuffer = false;
                rgDesc.bindTextureMS = false;
                rgDesc.colorFormat = graphicsFormat;
                rgDesc.depthBufferBits = (DepthBits)0;
                rgDesc.slices = 1;
                rgDesc.msaaSamples = MSAASamples.None;
                rgDesc.name = name;
                rgDesc.enableRandomWrite = true;
                rgDesc.isShadowMap = false;
                rgDesc.filterMode = FilterMode.Point;
                rgDesc.wrapMode = TextureWrapMode.Clamp;
                rgDesc.useMipMap = true;
                return renderGraph.CreateTexture(rgDesc);
            }
            return texture;
        }

        class ReflectionDenoiserPassData
        {
            internal HDReflectionDenoiser pass;
            // Camera Properties
            public int texWidth;
            public int texHeight;
            public int viewCount;

            //// De-noising parameters
            //public int maxKernelSize;
            //public float historyValidity;
            //public Vector4 historySizeAndScale;
            //// Current inverse resolution of the history buffer
            //public Vector2 historyBufferSize;
            //// Resolution at which the effect is rendered (Half the _Screensize if half res)
            //public Vector4 currentEffectResolution;
            //public float pixelSpreadTangent;
            //public int affectSmoothSurfaces;
            //public int singleReflectionBounce;
            //public float roughnessBasedDenoising;
            //
            //// Other parameters
            //public ComputeShader reflectionDenoiserCS;
            //public int temporalAccumulationKernel;
            //public int copyHistoryKernel;
            //public int bilateralFilterHKernel;
            //public int bilateralFilterVKernel;
            //public Texture2D reflectionFilterMapping;
            //
            public TextureHandle depthBuffer;
            //public TextureHandle historyDepth;
            public TextureHandle normalBuffer;
            public TextureHandle motionVectorBuffer;
            //public TextureHandle intermediateBuffer0;
            //public TextureHandle intermediateBuffer1;
            //public TextureHandle historySignal;
            //public TextureHandle noisyToOutputSignal;

            //
            internal TextureHandle directionBuffer;
            internal TextureHandle reflectionTracedBuffer;
            internal TextureHandle historyColorBuffer;
            internal TextureHandle historyDepthBuffer;
            internal TextureHandle historyhelpInfo;
            internal TextureHandle historyNumFramesAccumulatedBuffer;
            internal TextureHandle resolvedLightingBuffer;
            internal TextureHandle specularAndSecondMomentBuffer;
            //add
            internal TextureHandle specularLightHistoryBuffer;
            internal TextureHandle confidenceBuffer;
            internal TextureHandle alphaBuffer;
            public TextureHandle albedoBuffer;
            // 添加时空掩码相关
            internal TextureHandle SpatioMask;
            internal TextureHandle TemporalMask;
            internal TextureHandle historyAlbedo;
            internal TextureHandle historyNormal;
            public bool useAOV;
            //internal ComputeBufferHandle timestampBuffer;
            
            internal TextureHandle numFramesAccumulatedBuffer;
            internal TextureHandle filterOutputBuffer;
            internal TextureHandle reflectionDenoisedBuffer;
            internal TextureHandle debugTemporalCondidenceBuffer;

            internal TextureHandle filterOutputBlurBuffer;
        }

        public TextureHandle DenoiseRTR(RenderGraph renderGraph, HDCamera hdCamera, float historyValidity, int maxKernelSize, bool fullResolution, bool singleReflectionBounce, bool affectSmoothSurfaces,
            TextureHandle depthPyramid, TextureHandle normalBuffer, TextureHandle motionVectorBuffer, TextureHandle clearCoatTexture, TextureHandle lightingTexture, RTHandle historyBuffer, TextureHandle directionTexture, RTHandle historyDepth, RTHandle historyFramecount, RTHandle historyHelpInfo,TextureHandle albedo)
        {
            using (var builder = renderGraph.AddRenderPass<ReflectionDenoiserPassData>("Denoise ray traced reflections", out var passData, ProfilingSampler.Get(HDProfileId.RaytracingReflectionFilter)))
            {
                builder.EnableAsyncCompute(false);

                // Camera parameters
                passData.texWidth = hdCamera.actualWidth;
                passData.texHeight = hdCamera.actualHeight;
                passData.viewCount = hdCamera.viewCount;
                //// De-noising parameters
                //passData.historyValidity = historyValidity;
                //passData.historySizeAndScale = HDRenderPipeline.EvaluateRayTracingHistorySizeAndScale(hdCamera, historyBuffer);
                //passData.maxKernelSize = fullResolution ? maxKernelSize : maxKernelSize / 2;
                //passData.historyBufferSize = new Vector2(1.0f / (float)hdCamera.historyRTHandleProperties.currentRenderTargetSize.x, 1.0f / (float)hdCamera.historyRTHandleProperties.currentRenderTargetSize.y);
                //passData.currentEffectResolution = new Vector4(passData.texWidth, passData.texHeight, 1.0f / (float)passData.texWidth, 1.0f / (float)passData.texHeight);
                //passData.pixelSpreadTangent = HDRenderPipeline.GetPixelSpreadTangent(hdCamera.camera.fieldOfView, passData.texWidth, passData.texHeight);
                //passData.affectSmoothSurfaces = affectSmoothSurfaces ? 1 : 0;
                //passData.singleReflectionBounce = singleReflectionBounce ? 1 : 0;
                //passData.roughnessBasedDenoising = singleReflectionBounce ? 1 : 0;
                //
                //// Other parameters
                //passData.reflectionDenoiserCS = m_ReflectionDenoiserCS;
                //passData.temporalAccumulationKernel = fullResolution ? s_TemporalAccumulationFullResKernel : s_TemporalAccumulationHalfResKernel;
                //passData.copyHistoryKernel = s_CopyHistoryKernel;
                //passData.bilateralFilterHKernel = fullResolution ? s_BilateralFilterH_FRKernel : s_BilateralFilterH_HRKernel;
                //passData.bilateralFilterVKernel = fullResolution ? s_BilateralFilterV_FRKernel : s_BilateralFilterV_HRKernel;
                //passData.reflectionFilterMapping = m_ReflectionFilterMapping;
                //
                passData.depthBuffer = builder.ReadTexture(depthPyramid);
                passData.normalBuffer = builder.ReadTexture(normalBuffer);
                passData.motionVectorBuffer = builder.ReadTexture(motionVectorBuffer);
                //add
                passData.albedoBuffer = builder.ReadTexture(albedo);
                passData.useAOV = true;
                if (passData.useAOV)
                {
                    //var albedoHistory = hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.AlbedoAOV);
                    //TextureHandle albedoHistory = renderGraph.ImportTexture(hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.AlbedoAOV));
                    var normalHistory = hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.Normal);
                    //TextureHandle normalHistory = renderGraph.ImportTexture(hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.));

                    //passData.historyAlbedo = builder.ReadTexture(renderGraph.ImportTexture(albedoHistory));
                    //passData.historyAlbedo = builder.ReadTexture(albedoHistory);
                    //passData.historyNormal = builder.ReadTexture(normalHistory);
                    passData.historyNormal = builder.ReadTexture(renderGraph.ImportTexture(normalHistory));
                }
                //RTHandle depthT = hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.Depth);
                //passData.historyDepth = depthT != null ? renderGraph.ImportTexture(hdCamera.GetCurrentFrameRT((int)HDCameraFrameHistoryType.Depth)) : renderGraph.defaultResources.blackTextureXR;
                //
                //passData.intermediateBuffer0 = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //{ colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "IntermediateTexture0" });
                //passData.intermediateBuffer1 = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //{ colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "IntermediateTexture1" });
                //passData.historySignal = builder.ReadWriteTexture(renderGraph.ImportTexture(historyBuffer));
                //passData.noisyToOutputSignal = builder.ReadWriteTexture(lightingTexture);


                ////
                //var reflectionDenoisedBuffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "_ReflectionDenoisedBuffer", true, passData.texWidth, passData.texHeight);
                //var resolvedLightingBuffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "_ResolvedLightingBuffer", true, passData.texWidth, passData.texHeight);
                //var specularAndSecondMomentBuffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "_SpecularAndSecondMomentBuffer", true, passData.texWidth, passData.texHeight);
                //var numFramesAccumulatedBuffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R32_SFloat, "_NumFramesAccumulatedBuffer", true, passData.texWidth, passData.texHeight);
                //var filterOutputBufffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "_FilterOutputBuffer", true, passData.texWidth, passData.texHeight);
                //var filterOutputBlurBuffer = CreateRenderGraphTexture(renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "_FilterOutputBlurBuffer", true, passData.texWidth, passData.texHeight);
                //if(!m_HistoryColorTex.IsValid() || m_HistoryColorTex.Equals(TextureHandle.nullHandle))
                //{
                //    m_HistoryColorTex = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //    { colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "DenoisedHistoryColor" });
                //}
                //if (!m_HistoryDepthTex.IsValid() || m_HistoryDepthTex.Equals(TextureHandle.nullHandle))
                //{
                //    m_HistoryDepthTex = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //    { colorFormat = GraphicsFormat.R32_SFloat, enableRandomWrite = true, name = "DenoisedHistoryDepth" });
                //}
                //if (!m_HistoryNumFramesAccumulatedTex.IsValid() || m_HistoryNumFramesAccumulatedTex.Equals(TextureHandle.nullHandle))
                //{
                //    m_HistoryNumFramesAccumulatedTex = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //    { colorFormat = GraphicsFormat.R32_SFloat, enableRandomWrite = true, name = "DenoisedPrevNumFramesAccumulated" });
                //}
                //if (!m_HistoryHelpTex.IsValid() || m_HistoryHelpTex.Equals(TextureHandle.nullHandle))
                //{
                //    m_HistoryHelpTex = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                //    { colorFormat = GraphicsFormat.R32_UInt, enableRandomWrite = true, name = "DenoisedHistoryHelp" });
                //}
                //m_HistoryColorTex = GetRenderGraphSharedTexture(m_HistoryColorTex, renderGraph, GraphicsFormat.R16G16B16A16_SFloat, "DenoisedHistoryColor", passData.texWidth, passData.texHeight);
                //m_HistoryDepthTex = GetRenderGraphSharedTexture(m_HistoryDepthTex, renderGraph, GraphicsFormat.R32_SFloat, "DenoisedHistoryDepth", passData.texWidth, passData.texHeight);
                //m_HistoryNumFramesAccumulatedTex = GetRenderGraphSharedTexture(m_HistoryNumFramesAccumulatedTex, renderGraph, GraphicsFormat.R32_SFloat, "DenoisedPrevNumFramesAccumulated", passData.texWidth, passData.texHeight);
                //m_HistoryHelpTex = GetRenderGraphSharedTexture(m_HistoryHelpTex, renderGraph, GraphicsFormat.R32_UInt, "DenoisedHistoryHelp", passData.texWidth, passData.texHeight);
                
                //var historyColor = m_HistoryColorTex;
                //var historyDepth = m_HistoryDepthTex;
                //var historyNumFramesAccumulated = m_HistoryNumFramesAccumulatedTex;
                //var historyHelp = m_HistoryHelpTex;

                passData.directionBuffer = builder.ReadWriteTexture(directionTexture);
                passData.reflectionTracedBuffer = builder.ReadWriteTexture(lightingTexture);
                passData.historyColorBuffer = builder.ReadWriteTexture(renderGraph.ImportTexture(historyBuffer));
                passData.historyDepthBuffer = builder.ReadWriteTexture(renderGraph.ImportTexture(historyDepth));
                passData.historyNumFramesAccumulatedBuffer = builder.ReadWriteTexture(renderGraph.ImportTexture(historyFramecount));
                passData.historyhelpInfo = builder.ReadWriteTexture(renderGraph.ImportTexture(historyHelpInfo));
                passData.resolvedLightingBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                { colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_ResolvedLightingBuffer" });
                //builder.ReadWriteTexture(resolvedLightingBuffer);
                
                passData.specularAndSecondMomentBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                {  colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_SpecularAndSecondMomentBuffer" });
                //builder.ReadWriteTexture(specularAndSecondMomentBuffer);
                
                passData.numFramesAccumulatedBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                { colorFormat = GraphicsFormat.R32_SFloat, enableRandomWrite = true, name = "_NumFramesAccumulatedBuffer" });
                //builder.ReadWriteTexture(numFramesAccumulatedBuffer);
                
                passData.specularLightHistoryBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                    {  colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_SpecularLightHistoryRW" });
                //builder SpecularLightHistory
                
                passData.confidenceBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                    {  colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_ConfidenceRW" });
                //builder Confidence
                
                passData.alphaBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                    {  colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_AlphaRW" });
                //builder Alpha
                
                passData.historyAlbedo = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                    {  colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_HistoryAlbedo" });
                //builder historyAlbedo
                
                //passData.filterOutputBuffer = builder.ReadWriteTexture(filterOutputBufffer);
                passData.filterOutputBlurBuffer = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                { colorFormat = GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite = true, name = "_FilterOutputBlurBuffer" });//builder.ReadWriteTexture(filterOutputBlurBuffer);
                
                //passData.reflectionDenoisedBuffer = builder.ReadWriteTexture(reflectionDenoisedBuffer);
                passData.pass = this;

                //passData.historyhelpInfo = m_HistoryHelpTex;
                //add
                // 添加时空掩码计算
                passData.SpatioMask = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                { 
                    colorFormat = GraphicsFormat.R8_UNorm, 
                    enableRandomWrite = true, 
                    name = "_SpatioMaskRW" 
                });
                passData.TemporalMask = builder.CreateTransientTexture(new TextureDesc(Vector2.one, true, true)
                { 
                    colorFormat = GraphicsFormat.R16G16B16A16_SFloat, 
                    enableRandomWrite = true, 
                    name = "_TemporalMaskRW" 
                });
                
                //passData.timestampBuffer = renderGraph.ImportComputeBuffer(m_TimestampBuffer);
                

                builder.SetRenderFunc((ReflectionDenoiserPassData data, RenderGraphContext ctx) =>
                {
                    //// Evaluate the dispatch parameters
                    int tileSize = 8;
                    int numTilesX = (data.texWidth + (tileSize - 1)) / tileSize;
                    int numTilesY = (data.texHeight + (tileSize - 1)) / tileSize;
                    //
                    //// Input data
                    //ctx.cmd.SetComputeFloatParam(data.reflectionDenoiserCS, HDShaderIDs._HistoryValidity, data.historyValidity);
                    //ctx.cmd.SetComputeFloatParam(data.reflectionDenoiserCS, HDShaderIDs._PixelSpreadAngleTangent, data.pixelSpreadTangent);
                    //ctx.cmd.SetComputeVectorParam(data.reflectionDenoiserCS, HDShaderIDs._HistoryBufferSize, data.historyBufferSize);
                    //ctx.cmd.SetComputeVectorParam(data.reflectionDenoiserCS, HDShaderIDs._CurrentEffectResolution, data.currentEffectResolution);
                    //ctx.cmd.SetComputeVectorParam(data.reflectionDenoiserCS, HDShaderIDs._HistorySizeAndScale, data.historySizeAndScale);
                    //ctx.cmd.SetComputeIntParam(data.reflectionDenoiserCS, HDShaderIDs._AffectSmoothSurfaces, data.affectSmoothSurfaces);
                    //ctx.cmd.SetComputeIntParam(data.reflectionDenoiserCS, HDShaderIDs._SingleReflectionBounce, data.singleReflectionBounce);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._DenoiseInputTexture, data.noisyToOutputSignal);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, HDShaderIDs._DepthTexture, data.depthBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._HistoryDepthTexture, data.historyDepth);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._CameraMotionVectorsTexture, data.motionVectorBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._HistoryBuffer, data.historySignal);
                    //
                    //// Output texture
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._DenoiseOutputTextureRW, data.intermediateBuffer0);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.temporalAccumulationKernel, HDShaderIDs._SampleCountTextureRW, data.intermediateBuffer1);
                    //
                    //// Do the temporal accumulation
                    //ctx.cmd.DispatchCompute(data.reflectionDenoiserCS, data.temporalAccumulationKernel, numTilesX, numTilesY, data.viewCount);
                    //
                    //// Copy the accumulated signal into the history buffer
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.copyHistoryKernel, HDShaderIDs._DenoiseInputTexture, data.intermediateBuffer0);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.copyHistoryKernel, HDShaderIDs._DenoiseOutputTextureRW, data.historySignal);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.copyHistoryKernel, HDShaderIDs._SampleCountTextureRW, data.intermediateBuffer1);
                    //ctx.cmd.DispatchCompute(data.reflectionDenoiserCS, data.copyHistoryKernel, numTilesX, numTilesY, data.viewCount);
                    //
                    //// Horizontal pass of the bilateral filter
                    //ctx.cmd.SetComputeIntParam(data.reflectionDenoiserCS, HDShaderIDs._DenoiserFilterRadius, data.maxKernelSize);
                    //ctx.cmd.SetComputeFloatParam(data.reflectionDenoiserCS, HDShaderIDs._RoughnessBasedDenoising, data.roughnessBasedDenoising);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterHKernel, HDShaderIDs._DenoiseInputTexture, data.intermediateBuffer0);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterHKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterHKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterHKernel, HDShaderIDs._DenoiseOutputTextureRW, data.intermediateBuffer1);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterHKernel, HDShaderIDs._ReflectionFilterMapping, data.reflectionFilterMapping);
                    //ctx.cmd.DispatchCompute(data.reflectionDenoiserCS, data.bilateralFilterHKernel, numTilesX, numTilesY, data.viewCount);
                    //
                    //// Horizontal pass of the bilateral filter
                    //ctx.cmd.SetComputeIntParam(data.reflectionDenoiserCS, HDShaderIDs._DenoiserFilterRadius, data.maxKernelSize);
                    //ctx.cmd.SetComputeFloatParam(data.reflectionDenoiserCS, HDShaderIDs._RoughnessBasedDenoising, data.roughnessBasedDenoising);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterVKernel, HDShaderIDs._DenoiseInputTexture, data.intermediateBuffer1);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterVKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterVKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterVKernel, HDShaderIDs._DenoiseOutputTextureRW, data.noisyToOutputSignal);
                    //ctx.cmd.SetComputeTextureParam(data.reflectionDenoiserCS, data.bilateralFilterVKernel, HDShaderIDs._ReflectionFilterMapping, data.reflectionFilterMapping);
                    //ctx.cmd.DispatchCompute(data.reflectionDenoiserCS, data.bilateralFilterVKernel, numTilesX, numTilesY, data.viewCount);


                    ////
                    LocalKeyword ENABLE_REFLECTION_MATID = new LocalKeyword(m_ReflectionDenoiserCS_WXD, "ENABLE_REFLECTION_MATID");
                    ctx.cmd.SetKeyword(m_ReflectionDenoiserCS_WXD, ENABLE_REFLECTION_MATID, false);

                    CoreUtils.SetKeyword(m_ReflectionDenoiserCS_WXD, "ENABLE_TAA_MATID", false);

                    CoreUtils.SetKeyword(m_ReflectionDenoiserCS_WXD, "TAA_REFLECTION_DOT", false);

                    CoreUtils.SetKeyword(m_ReflectionDenoiserCS_WXD, "LOBE_CONFIDENCE", true);

                    CoreUtils.SetKeyword(m_ReflectionDenoiserCS_WXD, "ENABLE_REFLECTION_MERGE", true);

                    Vector4 historyUVMinMax = new Vector4(0, 0, 1, 1);
                    Vector4 historyGatherUVMinMax = new Vector4(0, 0, 1, 1);
                    //add
                    RTHandle historyNormal = data.historyNormal;


                    ctx.cmd.SetComputeVectorParam(m_ReflectionDenoiserCS_WXD, "_HistoryUVMinMax", historyUVMinMax);
                    ctx.cmd.SetComputeVectorParam(m_ReflectionDenoiserCS_WXD, "_HistoryGatherUVMinMax", historyGatherUVMinMax);

                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_DownSampleFactor", 1.0f);
                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_SpatialReconstructionKernelRadius", 8.0f);

                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_PrevSceneColorPreExposureCorrection", 1);
                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_TemporalMaxFramesAccumulated", 12.0f);
                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_TemporalNeighborhoodClampScale", 1);
                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_InvSubstrateMaxClosureCount", 1);
                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_HistoryDistanceThreshold", 0.03f);
                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_ResolveSamplenum", 5);

                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_ReflectionsStateFrameIndex", (int)hdCamera.cameraFrameCount);
                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_ReflectionsStateFrameIndexMod8", (int)hdCamera.cameraFrameCount % 8);
                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_ReflectionDownsampleFactor", 1);

                    ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_SpatialFilterKernelRadius", 8.0f);
                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_SpatialFilterNumSamples", 4);

                    ctx.cmd.SetComputeVectorParam(m_ReflectionDenoiserCS_WXD, "_jitterOffset", hdCamera.taaJitter);
                    ctx.cmd.SetComputeMatrixParam(m_ReflectionDenoiserCS_WXD, "_gpuNonJitteredVP_inverse", hdCamera.mainViewConstants.nonJitteredViewProjMatrix.inverse);
                    ctx.cmd.SetComputeMatrixParam(m_ReflectionDenoiserCS_WXD, "_gpuPreviousNonJitteredVP", hdCamera.mainViewConstants.prevViewProjMatrix);
                    ctx.cmd.SetComputeMatrixParam(m_ReflectionDenoiserCS_WXD, "relative_gpuNonJitteredVP_inverse", hdCamera.mainViewConstants.viewProjectionNoCameraTrans.inverse);

                    //Resolved 
                    int reflectionResolveKernel = m_ReflectionResolve_FRKernelGGX_UE;
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, HDShaderIDs._RaytracingDirectionBuffer, data.directionBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, "_SpecularLightingBuffer", passData.reflectionTracedBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, "_RWResolvedSpecularLightingBuffer", passData.resolvedLightingBuffer);
                    ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, reflectionResolveKernel, numTilesX, numTilesY, 1);


                    // Do the temporal accumulation
                    int temporalAccumulationKernel = m_TemporalAccumulationFullResKernelGGX_UE;

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, HDShaderIDs._RaytracingDirectionBuffer, data.directionBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_SpecularLightingBuffer", passData.resolvedLightingBuffer);

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_HistoryColorBuffer", passData.historyColorBuffer);

                    ctx.cmd.SetComputeIntParam(m_ReflectionDenoiserCS_WXD, "_EnableResolve", 1);

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_HistoryDepthBuffer", passData.historyDepthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_NumFramesAccumulatedBuffer", passData.historyNumFramesAccumulatedBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_SpecularAndSecondMomentBufferRW", passData.specularAndSecondMomentBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_NumFramesAccumulatedBufferRW", passData.numFramesAccumulatedBuffer);
                    //add
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_ConfidenceRW", passData.confidenceBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_AlphaRW", passData.alphaBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_SpecularLightHistoryRW", passData.specularLightHistoryBuffer);

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_TAAConfidence", passData.debugTemporalCondidenceBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, "_NormalAndRoughness", passData.historyhelpInfo);

                    ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, temporalAccumulationKernel, numTilesX, numTilesY, 1);

                    //Do the spatial Filter
                    int bilateralFilterKernel = m_BilateralFilter_FRKernelGGX_UE;

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, HDShaderIDs._RaytracingDirectionBuffer, data.directionBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, "_SpecularLightingAndSecondMomentBuffer", passData.specularAndSecondMomentBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, "_NumFramesAccumulatedBuffer", passData.numFramesAccumulatedBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, "_SpecularLightingBufferRW", passData.reflectionTracedBuffer);
                    ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, bilateralFilterKernel, numTilesX, numTilesY, 1);
                    
                    //add
                    // 开始CPU时间测量
                    //m_CPUTimer.Restart();
                    // 清空时间戳缓冲区
                    //int ClearTimestampKernel = m_ClearTimestampKernel;
                    /*if (ClearTimestampKernel != -1)
                    {
                        Debug.LogError($"Kernel 'SpatioTemporalMaskKernel' {ClearTimestampKernel} found in Compute Shader!");
                    }
                    ctx.cmd.SetComputeBufferParam(m_ReflectionDenoiserCS_WXD, ClearTimestampKernel, "_TimestampBuffer", passData.timestampBuffer);
                    ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, ClearTimestampKernel, 1, 1, 1);*/
                    // 使用ProfilingScope测量时空掩码计算时间
                    using (new ProfilingScope(ctx.cmd, m_SpatioTemporalMaskSampler))
                    {
                        int SpatioTemporalMaskKernel = m_SpatioTemporalMaskKernel;
                        
                        // 设置参数
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_AlbedoWeight", maskConfig.albedoWeight);
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_DepthWeight", maskConfig.depthWeight);
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_NormalWeight", maskConfig.normalWeight);
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_ThresholdK", maskConfig.thresholdK);
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_PositionLimitSquared", maskConfig.positionLimitSquared);
                        ctx.cmd.SetComputeFloatParam(m_ReflectionDenoiserCS_WXD, "_NormalLimitSquared", maskConfig.normalLimitSquared);
                        // 设置纹理
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_CameraColorTexture", passData.albedoBuffer);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_DepthTexture", passData.depthBuffer);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_NormalBufferTexture", passData.normalBuffer);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_CameraMotionVectorsTexture", passData.motionVectorBuffer);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_HistoryAlbedo", passData.historyAlbedo);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, HDShaderIDs._HistoryNormalTexture, data.historyNormal);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_HistoryDepth", passData.historyDepthBuffer);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_SpatioMaskRW", passData.SpatioMask);
                        ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, "_TemporalMaskRW", passData.TemporalMask);
                        /*ctx.cmd.SetComputeBufferParam(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel,"_TimestampBuffer", passData.timestampBuffer);*/
                        // 执行计算
                        ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, SpatioTemporalMaskKernel, numTilesX, numTilesY, data.viewCount);
                    }
                    // 测量其他操作的时间
                    /*using (new ProfilingScope(ctx.cmd, m_CopyHistorySampler))
                    {
                        // 更新历史帧数据
                        ctx.cmd.CopyTexture(passData.albedoBuffer, passData.historyAlbedo);
                        ctx.cmd.CopyTexture(passData.normalBuffer, passData.historyNormal);
                        // 结束CPU时间测量
                        //m_CPUTimer.Stop();
                    }*/

                    /*void ReadGPUTimingData(CommandBuffer cmd, ReflectionDenoiserPassData data)
                    {
                        // 从GPU读取时间戳数据
                        uint[] timestampData = new uint[4];
                        data.timestampBuffer.GetData(timestampData);

                        uint startTime = timestampData[0];
                        uint endTime = timestampData[2];

                        // 转换为毫秒（需要知道GPU频率，这里使用近似值）
                        float elapsedMS = (endTime - startTime) / 1000000.0f; // 假设GPU频率为1GHz

                        // 更新平均时间
                        m_AverageGPUTime = (m_AverageGPUTime * m_FrameCount + elapsedMS) / (m_FrameCount + 1);
                        m_FrameCount++;

                        // 每60帧输出一次性能数据
                        if (m_FrameCount % 60 == 0)
                        {
                            Debug.Log(
                                $"SpatioTemporalMask Performance - GPU: {elapsedMS:F3}ms, Avg: {m_AverageGPUTime:F3}ms, CPU: {m_CPUTimer.ElapsedMilliseconds:F3}ms");
                        }
                    }*/

                    // 读取GPU时间数据
                    //ReadGPUTimingData(ctx.cmd, data);
                    
                    //Copy History
                    int copyHistoryKernel = m_CopyHistoryKernel_UE;

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, HDShaderIDs._DepthTexture, data.depthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, HDShaderIDs._NormalBufferTexture, data.normalBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_CameraColorTexture", passData.albedoBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_CurrentColorBufferRW", passData.reflectionTracedBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_CurrentNumFramesAccumulatedBuffer", passData.numFramesAccumulatedBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_HistoryColorBufferRW", passData.historyColorBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_HistoryDepthBufferRW", passData.historyDepthBuffer);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_HistoryCameraColorTextureRW", passData.historyAlbedo);
                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_HistoryNumFramesAccumulatedBufferRW", passData.historyNumFramesAccumulatedBuffer);

                    ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, "_NormalAndRoughness", passData.historyhelpInfo);

                    ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS_WXD, copyHistoryKernel, numTilesX, numTilesY, 1);

                    //int superSampleKernel = m_SuperSample_Kernel;
                    //ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS, superSampleKernel, "_LowResResult", passData.filterOutputBuffer);
                    //ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS, superSampleKernel, "_TAAConfidence", passData.debugTemporalCondidenceBuffer);
                    //ctx.cmd.SetComputeTextureParam(m_ReflectionDenoiserCS, superSampleKernel, "_HighResResult", passData.reflectionDenoisedBuffer);
                    //ctx.cmd.DispatchCompute(m_ReflectionDenoiserCS, superSampleKernel, numTilesX, numTilesY, 1);
                });

                return passData.reflectionTracedBuffer;




            }
        }
    }
}
