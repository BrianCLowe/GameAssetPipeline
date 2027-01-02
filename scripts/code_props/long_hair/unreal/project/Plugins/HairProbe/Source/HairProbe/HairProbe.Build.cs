using UnrealBuildTool;
public class HairProbe : ModuleRules
{
	public HairProbe(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "RenderCore", "RHI", "Renderer", "HairStrandsCore" });
	}
}
