#pragma once
#include "Kismet/BlueprintFunctionLibrary.h"
#include "HairProbe.generated.h"
class UGroomComponent;
/** Throwaway test helper: writes the simulated guide points to a file. */
UCLASS()
class UHairProbe : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	/** Appends one frame: int32 points, int32 guides, int32 points per guide[], float3 world points[]. Returns the number of points. */
	UFUNCTION(BlueprintCallable, Category = "Hair Probe")
	static int32 DumpGuides(UGroomComponent* Groom, const FString& File);
};
