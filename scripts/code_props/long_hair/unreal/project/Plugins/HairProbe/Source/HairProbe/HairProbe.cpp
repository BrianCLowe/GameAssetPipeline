#include "HairProbe.h"
#include "GroomComponent.h"
#include "GroomInstance.h"
#include "GroomResources.h"
#include "HAL/FileManager.h"
#include "Modules/ModuleManager.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "Serialization/Archive.h"
IMPLEMENT_MODULE(FDefaultModuleImpl, HairProbe)

int32 UHairProbe::DumpGuides(UGroomComponent* Groom, const FString& File)
{
	if (!Groom) return 0;
	TArray<FVector3f> Points; TArray<int32> Counts;
	FlushRenderingCommands();
	for (uint32 Group = 0; Group < Groom->GetGroupCount(); ++Group)
	{
		const FHairGroupInstance* Inst = Groom->GetGroupInstance(Group);
		if (!Inst || !Inst->Guides.IsValid() || !Inst->Guides.bIsSimulationEnable || !Inst->Guides.DeformedResource) continue;
		TArray<uint32> Data[3]; bool bOk = true;
		ENQUEUE_RENDER_COMMAND(HairProbeRead)([&](FRHICommandListImmediate& RHICmdList)
		{
			FHairStrandsDeformedResource& D = *Inst->Guides.DeformedResource;
			const TRefCountPtr<FRDGPooledBuffer> Src[3] = { D.GetBuffer(FHairStrandsDeformedResource::Current).Buffer, D.GetPositionOffsetBuffer(FHairStrandsDeformedResource::Current).Buffer, Inst->Guides.RestResource->CurveBuffer.Buffer };
			const uint32 Size[3] = { uint32(Inst->Guides.GetData().GetNumPoints()) * 8u, 16u, uint32(Inst->Guides.GetData().GetNumCurves()) * 4u };
			FRHIGPUBufferReadback RB[3] = { FRHIGPUBufferReadback(TEXT("HP0")), FRHIGPUBufferReadback(TEXT("HP1")), FRHIGPUBufferReadback(TEXT("HP2")) };
			{
				FRDGBuilder G(RHICmdList);
				for (int32 i = 0; i < 3; ++i)
				{
					if (!Src[i] || Size[i] == 0u || Src[i]->GetSize() < Size[i]) { bOk = false; break; }
					AddEnqueueCopyPass(G, &RB[i], G.RegisterExternalBuffer(Src[i]), Size[i]);
				}
				G.Execute();
			}
			RHICmdList.SubmitAndBlockUntilGPUIdle();
			for (int32 i = 0; i < 3 && bOk; ++i)
			{
				if (const void* P = RB[i].Lock(Size[i])) Data[i].Append(static_cast<const uint32*>(P), Size[i] / 4u);
				RB[i].Unlock();
			}
		});
		FlushRenderingCommands();
		if (!bOk || Data[0].IsEmpty() || Data[1].IsEmpty() || Data[2].IsEmpty()) return 0;
		FVector3f Off; FMemory::Memcpy(&Off, Data[1].GetData(), sizeof(Off));
		const FTransform& W = Inst->GetCurrentLocalToWorld();
		for (const uint32 C : Data[2])
		{
			const int32 First = C & 0xFFFFFFu, N = C >> 24;
			if ((First + N) * 2 > Data[0].Num()) return 0;
			Counts.Add(N | int32(Group << 16)); // group in the high half
			for (int32 i = 0; i < N; ++i)
			{
				FFloat16 X, Y, Z; const uint32 A = Data[0][(First + i) * 2], B = Data[0][(First + i) * 2 + 1];
				X.Encoded = uint16(A & 0xFFFFu); Y.Encoded = uint16(A >> 16); Z.Encoded = uint16(B & 0xFFFFu);
				Points.Add(FVector3f(W.TransformPosition(FVector(X.GetFloat(), Y.GetFloat(), Z.GetFloat()) + FVector(Off))));
			}
		}
	}
	TUniquePtr<FArchive> Ar(IFileManager::Get().CreateFileWriter(*File, FILEWRITE_Append));
	if (!Ar) return 0;
	int32 NP = Points.Num(), NC = Counts.Num();
	*Ar << NP; *Ar << NC;
	Ar->Serialize(Counts.GetData(), NC * 4);
	Ar->Serialize(Points.GetData(), int64(NP) * 12);
	return NP;
}
